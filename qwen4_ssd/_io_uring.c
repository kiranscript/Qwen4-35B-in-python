#define _GNU_SOURCE
#include <errno.h>
#include <linux/io_uring.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#define Q4_MAX_QD 8U

typedef struct q4_uring {
    int ring_fd, file_fd, enter_error;
    unsigned int max_qd;
    void *sq_ring, *cq_ring;
    size_t sq_ring_sz, cq_ring_sz, sqes_sz;
    struct io_uring_sqe *sqes;
    struct io_uring_cqe *cqes;
    uint32_t *sq_head, *sq_tail, *sq_mask, *sq_array, *cq_head, *cq_tail, *cq_mask;
} q4_uring_t;

void q4_uring_destroy(q4_uring_t *r) {
    if (!r) return;
    if (r->sqes && r->sqes != MAP_FAILED) munmap(r->sqes, r->sqes_sz);
    if (r->cq_ring && r->cq_ring != MAP_FAILED && r->cq_ring != r->sq_ring) munmap(r->cq_ring, r->cq_ring_sz);
    if (r->sq_ring && r->sq_ring != MAP_FAILED) munmap(r->sq_ring, r->sq_ring_sz);
    if (r->ring_fd >= 0) close(r->ring_fd);
    free(r);
}

q4_uring_t *q4_uring_create(int fd, unsigned int max_qd) {
    if (!max_qd || max_qd > Q4_MAX_QD) {
        errno = EINVAL;
        return NULL;
    }
    int saved_errno;
    struct io_uring_params p = {0};
    int rfd = (int)syscall(SYS_io_uring_setup, max_qd, &p);
    if (rfd < 0) return NULL;
    q4_uring_t *r = calloc(1, sizeof(*r));
    if (!r) {
        close(rfd);
        errno = ENOMEM;
        return NULL;
    }
    r->ring_fd = rfd;
    r->file_fd = fd;
    r->max_qd = max_qd;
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
    r->sq_head = (uint32_t *)(sq + p.sq_off.head);
    r->sq_tail = (uint32_t *)(sq + p.sq_off.tail);
    r->sq_mask = (uint32_t *)(sq + p.sq_off.ring_mask);
    r->sq_array = (uint32_t *)(sq + p.sq_off.array);
    r->cq_head = (uint32_t *)(cq + p.cq_off.head);
    r->cq_tail = (uint32_t *)(cq + p.cq_off.tail);
    r->cq_mask = (uint32_t *)(cq + p.cq_off.ring_mask);
    r->cqes = (struct io_uring_cqe *)(cq + p.cq_off.cqes);
    return r;
fail:
    saved_errno = errno;
    q4_uring_destroy(r);
    errno = saved_errno;
    return NULL;
}

/* One caller owns this ring. It supplies at most one wave of buffers and
 * keeps them live until all completions, including failed reads, are reaped. */
int q4_uring_read_batch(q4_uring_t *r, unsigned int n, const uint64_t *offset,
                        const uint32_t *length, void *const *buffer, int64_t *result) {
    if (!r || n > r->max_qd) return -EINVAL;
    if (r->enter_error) return -r->enter_error;
    if (!n) return 0;
    uint32_t tail = *r->sq_tail;
    if (tail != __atomic_load_n(r->sq_head, __ATOMIC_ACQUIRE)) return -EBUSY;
    for (unsigned int i = 0; i < n; i++) {
        uint32_t slot = (tail + i) & *r->sq_mask;
        struct io_uring_sqe *sqe = &r->sqes[slot];
        memset(sqe, 0, sizeof(*sqe));
        sqe->opcode = IORING_OP_READ;
        sqe->fd = r->file_fd;
        sqe->off = offset[i];
        sqe->addr = (uintptr_t)buffer[i];
        sqe->len = length[i];
        sqe->user_data = i;
        r->sq_array[slot] = slot;
    }
    __atomic_store_n(r->sq_tail, tail + n, __ATOMIC_RELEASE);

    uint32_t done = 0;
    while (done < n) {
        uint32_t pending = tail + n - __atomic_load_n(r->sq_head, __ATOMIC_ACQUIRE);
        long rc = syscall(SYS_io_uring_enter, r->ring_fd, pending, 1U,
                          IORING_ENTER_GETEVENTS, NULL, 0);
        if (rc < 0) {
            if (errno == EINTR || errno == EAGAIN) continue;
            /* A partial submission may still own SQEs. Never reuse this ring
             * or interpret its completions as belonging to a later batch. */
            r->enter_error = errno;
            return -r->enter_error;
        }
        uint32_t head = *r->cq_head;
        uint32_t end = __atomic_load_n(r->cq_tail, __ATOMIC_ACQUIRE);
        while (head != end) {
            struct io_uring_cqe *cqe = &r->cqes[head & *r->cq_mask];
            result[cqe->user_data] = cqe->res;
            head++;
            done++;
        }
        __atomic_store_n(r->cq_head, head, __ATOMIC_RELEASE);
    }
    return 0;
}
