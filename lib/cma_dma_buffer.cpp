#include "dxrt/cma_dma_buffer.h"
#include "dxrt/driver.h"
#include "dxrt/device_core.h"

#include <sys/mman.h>
#include <sys/ioctl.h>
#include <fcntl.h>
#include <unistd.h>
#include <cstring>
#include <linux/dma-heap.h>
#include <linux/dma-buf.h>

namespace dxrt {

bool CmaDmaBuffer::IsAvailable() {
    int fd = open("/dev/dma_heap/cma", O_RDWR);
    if (fd >= 0) { close(fd); return true; }
    return false;
}

CmaDmaBuffer::CmaDmaBuffer(size_t size) { allocate(size); }
CmaDmaBuffer::~CmaDmaBuffer() { release(); }

CmaDmaBuffer::CmaDmaBuffer(CmaDmaBuffer&& other) noexcept
    : heap_fd_(other.heap_fd_), dma_buf_fd_(other.dma_buf_fd_),
      vaddr_(other.vaddr_), phys_addr_(other.phys_addr_), size_(other.size_) {
    other.heap_fd_ = -1; other.dma_buf_fd_ = -1;
    other.vaddr_ = nullptr; other.phys_addr_ = 0; other.size_ = 0;
}

CmaDmaBuffer& CmaDmaBuffer::operator=(CmaDmaBuffer&& other) noexcept {
    if (this != &other) {
        release();
        heap_fd_ = other.heap_fd_; dma_buf_fd_ = other.dma_buf_fd_;
        vaddr_ = other.vaddr_; phys_addr_ = other.phys_addr_; size_ = other.size_;
        other.heap_fd_ = -1; other.dma_buf_fd_ = -1;
        other.vaddr_ = nullptr; other.phys_addr_ = 0; other.size_ = 0;
    }
    return *this;
}

bool CmaDmaBuffer::allocate(size_t sz) {
    heap_fd_ = open("/dev/dma_heap/cma", O_RDWR | O_CLOEXEC);
    if (heap_fd_ < 0) return false;

    struct dma_heap_allocation_data alloc_data;
    memset(&alloc_data, 0, sizeof(alloc_data));
    alloc_data.len = sz;
    alloc_data.fd_flags = O_RDWR | O_CLOEXEC;

    if (ioctl(heap_fd_, DMA_HEAP_IOCTL_ALLOC, &alloc_data) < 0) {
        close(heap_fd_); heap_fd_ = -1; return false;
    }

    dma_buf_fd_ = alloc_data.fd;
    size_ = sz;

    vaddr_ = mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_SHARED, dma_buf_fd_, 0);
    if (vaddr_ == MAP_FAILED) {
        vaddr_ = nullptr;
        close(dma_buf_fd_); dma_buf_fd_ = -1;
        close(heap_fd_); heap_fd_ = -1;
        return false;
    }
    return true;
}

bool CmaDmaBuffer::resolvePhysAddr(DeviceCore* core) {
    if (!isValid() || !core) return false;
    dxrt_dmabuf_import_t req;
    memset(&req, 0, sizeof(req));
    req.dmabuf_fd = dma_buf_fd_;
    req.size = static_cast<uint32_t>(size_);
    int ret = core->Process(dxrt::dxrt_cmd_t::DXRT_CMD_IMPORT_DMABUF,
                            static_cast<void*>(&req));
    if (ret != 0) return false;
    phys_addr_ = req.dma_addr;
    return phys_addr_ != 0;
}

void CmaDmaBuffer::syncForDevice() {
    if (dma_buf_fd_ < 0) return;
    struct dma_buf_sync sync;
    memset(&sync, 0, sizeof(sync));
    sync.flags = DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE;
    ioctl(dma_buf_fd_, DMA_BUF_IOCTL_SYNC, &sync);
}

void CmaDmaBuffer::syncForCpu() {
    if (dma_buf_fd_ < 0) return;
    struct dma_buf_sync sync;
    memset(&sync, 0, sizeof(sync));
    sync.flags = DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ;
    ioctl(dma_buf_fd_, DMA_BUF_IOCTL_SYNC, &sync);
}

void CmaDmaBuffer::release() {
    if (vaddr_ && size_ > 0) { munmap(vaddr_, size_); vaddr_ = nullptr; }
    if (dma_buf_fd_ >= 0) { close(dma_buf_fd_); dma_buf_fd_ = -1; }
    if (heap_fd_ >= 0) { close(heap_fd_); heap_fd_ = -1; }
    phys_addr_ = 0; size_ = 0;
}

}  // namespace dxrt
