/* A rolling io_uring reader: raw syscalls, no liburing.
 *
 * Reads are submitted in groups. Up to Q4_MAX_INFLIGHT reads stay in the ring at once and submitting more simply
 * blocks until the oldest complete (no waves). A group can be waited on, or checked without blocking. One thread owns
 * a ring. The caller keeps every destination buffer alive and in place until its group has been waited on.
 *
 * Destinations, file offsets and lengths must be 4 KiB aligned (O_DIRECT). A read that runs past the end of the file
 * is expected to come back short, by exactly the bytes the file has left.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <linux/io_uring.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

#define Q4_GROUPS 4096U
#define Q4_RING_ENTRIES 512U
#define Q4_MAX_INFLIGHT 480U

typedef struct q4_ring {
    int file_fd, ring_fd, broken;
    uint64_t file_size;
    unsigned int chunk, inflight;
    size_t sq_ring_sz, cq_ring_sz, sqes_sz;
    void *sq_ring, *cq_ring;
    struct io_uring_sqe *sqes;
    struct io_uring_cqe *cqes;
    uint32_t *sq_tail, *sq_mask, *sq_array, *cq_head, *cq_tail, *cq_mask;
    int pending[Q4_GROUPS], failure[Q4_GROUPS];
} q4_ring_t;

void q4_ring_close(q4_ring_t *r) {
    if (!r) return;
    if (r->sqes && r->sqes != MAP_FAILED) munmap(r->sqes, r->sqes_sz);
    if (r->cq_ring && r->cq_ring != MAP_FAILED && r->cq_ring != r->sq_ring) munmap(r->cq_ring, r->cq_ring_sz);
    if (r->sq_ring && r->sq_ring != MAP_FAILED) munmap(r->sq_ring, r->sq_ring_sz);
    if (r->ring_fd >= 0) close(r->ring_fd);
    free(r);
}

/* chunk: reads longer than this many bytes are split into several reads. NULL on failure, with errno set. */
q4_ring_t *q4_ring_open(int file_fd, unsigned int chunk) {
    struct stat st;
    if (!chunk || fstat(file_fd, &st) != 0) {
        if (!chunk) errno = EINVAL;
        return NULL;
    }
    struct io_uring_params p = {0};
    int rfd = (int)syscall(SYS_io_uring_setup, Q4_RING_ENTRIES, &p);
    if (rfd < 0) return NULL;
    q4_ring_t *r = calloc(1, sizeof(*r));
    if (!r) {
        close(rfd);
        errno = ENOMEM;
        return NULL;
    }
    r->ring_fd = rfd;
    r->file_fd = file_fd;
    r->file_size = (uint64_t)st.st_size;
    r->chunk = chunk;
    r->sq_ring_sz = p.sq_off.array + p.sq_entries * sizeof(uint32_t);
    r->cq_ring_sz = p.cq_off.cqes + p.cq_entries * sizeof(struct io_uring_cqe);
    if (p.features & IORING_FEAT_SINGLE_MMAP) {
        if (r->cq_ring_sz > r->sq_ring_sz) r->sq_ring_sz = r->cq_ring_sz;
        r->cq_ring_sz = r->sq_ring_sz;
    }
    int prot = PROT_READ | PROT_WRITE, flags = MAP_SHARED | MAP_POPULATE;
    r->sq_ring = mmap(NULL, r->sq_ring_sz, prot, flags, rfd, IORING_OFF_SQ_RING);
    if (r->sq_ring == MAP_FAILED) goto fail;
    r->cq_ring = (p.features & IORING_FEAT_SINGLE_MMAP)
        ? r->sq_ring
        : mmap(NULL, r->cq_ring_sz, prot, flags, rfd, IORING_OFF_CQ_RING);
    if (r->cq_ring == MAP_FAILED) goto fail;
    r->sqes_sz = p.sq_entries * sizeof(struct io_uring_sqe);
    r->sqes = mmap(NULL, r->sqes_sz, prot, flags, rfd, IORING_OFF_SQES);
    if (r->sqes == MAP_FAILED) goto fail;
    char *sq = (char *)r->sq_ring, *cq = (char *)r->cq_ring;
    r->sq_tail = (uint32_t *)(sq + p.sq_off.tail);
    r->sq_mask = (uint32_t *)(sq + p.sq_off.ring_mask);
    r->sq_array = (uint32_t *)(sq + p.sq_off.array);
    r->cq_head = (uint32_t *)(cq + p.cq_off.head);
    r->cq_tail = (uint32_t *)(cq + p.cq_off.tail);
    r->cq_mask = (uint32_t *)(cq + p.cq_off.ring_mask);
    r->cqes = (struct io_uring_cqe *)(cq + p.cq_off.cqes);
    return r;
fail: {
        int saved = errno;
        q4_ring_close(r);
        errno = saved;
        return NULL;
    }
}

/* Take every completion that has arrived. The user data holds the group and the bytes the read should return. */
static void reap(q4_ring_t *r) {
    uint32_t head = *r->cq_head;
    while (head != __atomic_load_n(r->cq_tail, __ATOMIC_ACQUIRE)) {
        struct io_uring_cqe *cqe = &r->cqes[head & *r->cq_mask];
        uint32_t group = (uint32_t)(cqe->user_data >> 32);
        if (cqe->res != (int32_t)(uint32_t)cqe->user_data && !r->failure[group])
            r->failure[group] = cqe->res < 0 ? cqe->res : -EIO;
        r->pending[group]--;
        r->inflight--;
        head++;
    }
    __atomic_store_n(r->cq_head, head, __ATOMIC_RELEASE);
}

static void enter(q4_ring_t *r, unsigned int submit, unsigned int min_complete) {
    while (syscall(SYS_io_uring_enter, r->ring_fd, submit, min_complete,
                   min_complete ? IORING_ENTER_GETEVENTS : 0, NULL, 0) < 0) {
        if (errno != EINTR && errno != EAGAIN) {
            r->broken = -errno;
            return;
        }
    }
}

/* Queue n reads as one group (1 .. Q4_GROUPS-1). Returns 0, or -errno if the ring is broken; then the caller must
 * still wait for the group before it frees any buffer. */
int q4_ring_submit(q4_ring_t *r, unsigned int n, const uint64_t *offset, const uint32_t *length,
                   const uint64_t *address, int group) {
    if (!r || group <= 0 || group >= (int)Q4_GROUPS) return -EINVAL;
    unsigned int queued = 0;
    for (unsigned int i = 0; i < n && !r->broken; i++) {
        for (uint32_t done = 0; done < length[i] && !r->broken; done += r->chunk) {
            while (r->inflight >= Q4_MAX_INFLIGHT && !r->broken) {
                enter(r, queued, 1);
                queued = 0;
                reap(r);
            }
            if (r->broken) break;
            uint64_t at = offset[i] + done;
            uint32_t len = length[i] - done < r->chunk ? length[i] - done : r->chunk;
            uint32_t expect = at >= r->file_size ? 0 : (r->file_size - at < len ? (uint32_t)(r->file_size - at) : len);
            uint32_t tail = *r->sq_tail, slot = tail & *r->sq_mask;
            struct io_uring_sqe *sqe = &r->sqes[slot];
            memset(sqe, 0, sizeof(*sqe));
            sqe->opcode = IORING_OP_READ;
            sqe->fd = r->file_fd;
            sqe->off = at;
            sqe->addr = address[i] + done;
            sqe->len = len;
            sqe->user_data = ((uint64_t)group << 32) | expect;
            r->sq_array[slot] = slot;
            __atomic_store_n(r->sq_tail, tail + 1, __ATOMIC_RELEASE);
            r->pending[group]++;
            r->inflight++;
            queued++;
        }
    }
    if (queued && !r->broken) enter(r, queued, 0);
    return r->broken;
}

/* 1 when every read of the group has completed (successfully or not), else 0. Never blocks. */
int q4_ring_done(q4_ring_t *r, int group) {
    reap(r);
    return r->pending[group] == 0;
}

/* Block until the group is complete. Returns 0, or -errno of its first failed read (-EIO for a short read). The
 * group is then free to be used again. */
int q4_ring_wait(q4_ring_t *r, int group) {
    reap(r);
    while (r->pending[group] && !r->broken) {
        enter(r, 0, 1);
        reap(r);
    }
    int result = r->failure[group] ? r->failure[group] : (r->pending[group] ? r->broken : 0);
    r->failure[group] = 0;
    return result;
}
