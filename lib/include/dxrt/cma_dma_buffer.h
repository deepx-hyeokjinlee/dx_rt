#pragma once
#include <cstdint>
#include <cstddef>
#include <memory>

namespace dxrt {

class DeviceCore;

class CmaDmaBuffer {
public:
    static bool IsAvailable();
    explicit CmaDmaBuffer(size_t size);
    ~CmaDmaBuffer();

    CmaDmaBuffer(const CmaDmaBuffer&) = delete;
    CmaDmaBuffer& operator=(const CmaDmaBuffer&) = delete;
    CmaDmaBuffer(CmaDmaBuffer&& other) noexcept;
    CmaDmaBuffer& operator=(CmaDmaBuffer&& other) noexcept;

    bool isValid() const { return vaddr_ != nullptr; }
    void* vaddr() const { return vaddr_; }
    int fd() const { return dma_buf_fd_; }
    size_t size() const { return size_; }
    uint64_t physAddr() const { return phys_addr_; }

    bool resolvePhysAddr(DeviceCore* core);
    void syncForDevice();
    void syncForCpu();

private:
    int heap_fd_ = -1;
    int dma_buf_fd_ = -1;
    void* vaddr_ = nullptr;
    uint64_t phys_addr_ = 0;
    size_t size_ = 0;

    bool allocate(size_t size);
    void release();
};

}  // namespace dxrt
