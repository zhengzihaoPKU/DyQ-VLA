 
#pragma once

 

#include <vector>

#include "cutlass/cutlass.h"
#include "cutlass/tensor_ref.h"
#include "cutlass/tensor_view.h"
#include "cutlass/fast_math.h"

#include "device_memory.h"

namespace cutlass {

 

 
template <
   
  typename Element_,
   
  typename Layout_
>
class HostTensor {
public:

   
  using Element = Element_;

   
  using Layout = Layout_;

   
  static int const kRank = Layout::kRank;

   
  using Index = typename Layout::Index;

   
  using LongIndex = typename Layout::LongIndex;

   
  using TensorCoord = typename Layout::TensorCoord;

   
  using Stride = typename Layout::Stride;

   
  using TensorRef = TensorRef<Element, Layout>;

   
  using ConstTensorRef = typename TensorRef::ConstTensorRef;

   
  using TensorView = TensorView<Element, Layout>;

   
  using ConstTensorView = typename TensorView::ConstTensorView;

   
  using Reference = typename TensorRef::Reference;

   
  using ConstReference = typename ConstTensorRef::Reference;

private:
  using StorageUnit = typename platform::conditional_t<std::is_same_v<Element, bool>, uint8_t,             
                                  typename platform::conditional_t<sizeof_bits<Element>::value % 8 == 0,   
                                      Element, uint8_t>>;
  using StorageContainerCalculator = cutlass::detail::StorageContainerCalculator<Element, StorageUnit>;
  static constexpr int kContainerTypeNumBits = StorageContainerCalculator::kContainerTypeNumBits;
  static constexpr int kContainerTypeNumLogicalElements = StorageContainerCalculator::kContainerTypeNumLogicalElements;
  static constexpr int kContainerTypeNumBytes = StorageContainerCalculator::kContainerTypeNumBytes;
  static constexpr int kContainerTypeNumStorageUnit = StorageContainerCalculator::kContainerTypeNumStorageUnit;

   
   
   

   
  TensorCoord extent_;

   
  Layout layout_;

   
  std::vector<StorageUnit> host_;

   
  device_memory::allocation<StorageUnit> device_;

   
  size_t count_to_container_storage_unit_count(size_t count) {
    return (count + kContainerTypeNumLogicalElements - 1) / kContainerTypeNumLogicalElements * kContainerTypeNumStorageUnit;
  }

public:
   
   
   

   
  HostTensor() {}

   
  HostTensor(
    TensorCoord const &extent,
    bool device_backed = true
  ) {

    this->reset(extent, Layout::packed(extent), device_backed);
  }

   
  HostTensor(
    TensorCoord const &extent,
    Layout const &layout,
    bool device_backed = true
  ) {

    this->reset(extent, layout, device_backed);
  }

  ~HostTensor() { }

   
  void reset() {
    extent_ = TensorCoord();
    layout_ = Layout::packed(extent_);

    host_.clear();
    device_.reset();
  }

   
  void reserve(
    size_t count,                                         
    bool device_backed_ = true) {                         
#if (CUTLASS_DEBUG_TRACE_LEVEL > 1)
    CUTLASS_TRACE_HOST("cutlass::HostTensor::reserve(count=" << count << ", device_backed_=" << (device_backed_ ? "true" : "false") << ")");
#endif

    device_.reset();
    host_.clear();

    size_t count_container = count_to_container_storage_unit_count(count);
#if (CUTLASS_DEBUG_TRACE_LEVEL > 1)
    CUTLASS_TRACE_HOST("cutlass::HostTensor::reserve: host_.resize(" << count_container << ")");
#endif    
    host_.resize(count_container);

     
    StorageUnit* device_memory = nullptr;
    if (device_backed_) {
#if (CUTLASS_DEBUG_TRACE_LEVEL > 1)
      CUTLASS_TRACE_HOST("cutlass::HostTensor::reserve: device_memory::allocate(" << count_container << ")");
#endif
      device_memory = device_memory::allocate<StorageUnit>(count_container);
    }
    device_.reset(device_memory, device_backed_ ? count_container : 0);
  }

   
   
  void reset(
    TensorCoord const &extent,                            
    Layout const &layout,                                 
    bool device_backed_ = true) {                         

    extent_ = extent;
    layout_ = layout;

    reserve(size_t(layout_.capacity(extent_)), device_backed_);
  }

   
   
  void reset(
    TensorCoord const &extent,                            
    bool device_backed_ = true) {                         

    reset(extent, Layout::packed(extent), device_backed_);
  }

   
   
  void resize(
    TensorCoord const &extent,                            
    Layout const &layout,                                 
    bool device_backed_ = true) {                         

    extent_ = extent;
    layout_ = layout;

    LongIndex new_size = size_t(layout_.capacity(extent_));
    LongIndex new_size_container = count_to_container_storage_unit_count((layout_.capacity(extent_)));

    if (static_cast<decltype(host_.size())>(new_size_container) > host_.size()) {
      reserve(new_size, device_backed_);
    }
  }

   
   
  void resize(
    TensorCoord const &extent,                            
    bool device_backed_ = true) {                         

    resize(extent, Layout::packed(extent), device_backed_);
  }

   
  size_t size() const {
    return layout_.capacity(extent_);
  }

   
  LongIndex capacity() const {
    return host_.size() / kContainerTypeNumStorageUnit * kContainerTypeNumLogicalElements;
  }

   
  Element * host_data() { return reinterpret_cast<Element *>(host_.data()); }

   
  Element * host_data_ptr_offset(LongIndex ptr_element_offset) { return &ReferenceFactory<Element>::get(host_data(), ptr_element_offset); }

   
  Reference host_data(LongIndex idx) {
    return ReferenceFactory<Element>::get(host_data(), idx);
  }

   
  Element const * host_data() const { return reinterpret_cast<Element const *>(host_.data()); }

   
  Element const * host_data_ptr_offset(LongIndex ptr_element_offset) const { return &ReferenceFactory<Element>::get(host_data(), ptr_element_offset); }

   
  ConstReference host_data(LongIndex idx) const {
    return ReferenceFactory<Element const>::get(host_data(), idx);
  }

   
  Element * device_data() { return reinterpret_cast<Element *>(device_.get()); }

   
  Element const * device_data() const { return reinterpret_cast<Element const *>(device_.get()); }

   
  Element * device_data_ptr_offset(LongIndex ptr_element_offset) { return &ReferenceFactory<Element>::get(device_data(), ptr_element_offset); }

   
  Element const * device_data_ptr_offset(LongIndex ptr_element_offset) const { return &ReferenceFactory<Element>::get(device_data(), ptr_element_offset); }

   
  TensorRef host_ref(LongIndex ptr_element_offset=0) { return TensorRef(host_data_ptr_offset(ptr_element_offset), layout_); }

   
  ConstTensorRef host_ref(LongIndex ptr_element_offset=0) const { return ConstTensorRef(host_data_ptr_offset(ptr_element_offset), layout_); }

   
  TensorRef device_ref(LongIndex ptr_element_offset=0) {
    return TensorRef(device_data_ptr_offset(ptr_element_offset), layout_);
  }

   
  ConstTensorRef device_ref(LongIndex ptr_element_offset=0) const {
    return TensorRef(device_data_ptr_offset(ptr_element_offset), layout_);
  }

   
  TensorView host_view(LongIndex ptr_element_offset=0) {
    return TensorView(host_data_ptr_offset(ptr_element_offset), layout_, extent_);
  }

   
  ConstTensorView host_view(LongIndex ptr_element_offset=0) const {
    return ConstTensorView(host_data_ptr_offset(ptr_element_offset), layout_, extent_);
  }

   
  TensorView device_view(LongIndex ptr_element_offset=0) {
    return TensorView(device_data_ptr_offset(ptr_element_offset), layout_, extent_);
  }

   
  ConstTensorView device_view(LongIndex ptr_element_offset=0) const {
    return ConstTensorView(device_data_ptr_offset(ptr_element_offset), layout_, extent_);
  }

   
  bool device_backed() const {
    return (device_.get() == nullptr) ? false : true;
  }


   
  Layout & layout() {
    return layout_;
  }

   
  Layout layout() const {
    return layout_;
  }

   
  Stride stride() const {
    return layout_.stride();
  }

   
  Stride & stride() {
    return layout_.stride();
  }

   
  LongIndex stride(int dim) const {
    return layout_.stride().at(dim);
  }

   
  LongIndex & stride(int dim) {
    return layout_.stride().at(dim);
  }

   
  LongIndex offset(TensorCoord const& coord) const {
    return layout_(coord);
  }

   
  Reference at(TensorCoord const& coord) {
    return host_data(offset(coord));
  }

   
  ConstReference at(TensorCoord const& coord) const {
    return host_data(offset(coord));
  }

   
  TensorCoord extent() const {
    return extent_;
  }

   
  TensorCoord & extent() {
    return extent_;
  }

   
  void sync_host() {
    if (device_backed()) {
      device_memory::copy_to_host(
          host_.data(), device_.get(), device_.size());
    }
  }

   
  void sync_device() {
    if (device_backed()) {
      device_memory::copy_to_device(
          device_.get(), host_.data(), host_.size());
    }
  }

   
  void copy_in_device_to_host(
    Element const* ptr_device,         
    LongIndex count = -1) {            

    if (count < 0) {
      count = capacity();
    }
    else {
      count = __NV_STD_MIN(capacity(), count);
    }
    size_t container_count = count_to_container_storage_unit_count(count);
    device_memory::copy_to_host(
      host_.data(), reinterpret_cast<StorageUnit const *>(ptr_device), container_count);
  }

   
  void copy_in_device_to_device(
    Element const* ptr_device,         
    LongIndex count = -1) {            

    if (count < 0) {
      count = capacity();
    }
    else {
      count = __NV_STD_MIN(capacity(), count);
    }
    size_t container_count = count_to_container_storage_unit_count(count);
    device_memory::copy_device_to_device(
      device_.get(), reinterpret_cast<StorageUnit const *>(ptr_device), container_count);
  }

   
  void copy_in_host_to_device(
    Element const* ptr_host,           
    LongIndex count = -1) {            

    if (count < 0) {
      count = capacity();
    }
    else {
      count = __NV_STD_MIN(capacity(), count);
    }
    size_t container_count = count_to_container_storage_unit_count(count);
    device_memory::copy_to_device(
      device_.get(), reinterpret_cast<StorageUnit const *>(ptr_host), container_count);
  }

   
  void copy_in_host_to_host(
    Element const* ptr_host,           
    LongIndex count = -1) {            

    if (count < 0) {
      count = capacity();
    }
    else {
      count = __NV_STD_MIN(capacity(), count);
    }
    size_t container_count = count_to_container_storage_unit_count(count);
    device_memory::copy_host_to_host(
      host_.data(), reinterpret_cast<StorageUnit const *>(ptr_host), container_count);
  }

   
  void copy_out_device_to_host(
    Element * ptr_host,                
    LongIndex count = -1) const {      

    if (count < 0) {
      count = capacity();
    }
    else {
      count = __NV_STD_MIN(capacity(), count);
    }
    size_t container_count = count_to_container_storage_unit_count(count);
    device_memory::copy_to_host(
      reinterpret_cast<StorageUnit *>(ptr_host), device_.get(), container_count);
  }

   
  void copy_out_device_to_device(
    Element * ptr_device,              
    LongIndex count = -1) const {      

    if (count < 0) {
      count = capacity();
    }
    else {
      count = __NV_STD_MIN(capacity(), count);
    }
    size_t container_count = count_to_container_storage_unit_count(count);
    device_memory::copy_device_to_device(
      reinterpret_cast<StorageUnit *>(ptr_device), device_.get(), container_count);
  }

   
  void copy_out_host_to_device(
    Element * ptr_device,              
    LongIndex count = -1) const {      

    if (count < 0) {
      count = capacity();
    }
    else {
      count = __NV_STD_MIN(capacity(), count);
    }
    size_t container_count = count_to_container_storage_unit_count(count);
    device_memory::copy_to_device(
      reinterpret_cast<StorageUnit *>(ptr_device), host_.data(), container_count);
  }

   
  void copy_out_host_to_host(
    Element * ptr_host,                
    LongIndex count = -1) const {      

    if (count < 0) {
      count = capacity();
    }
    else {
      count = __NV_STD_MIN(capacity(), count);
    }
    size_t container_count = count_to_container_storage_unit_count(count);
    device_memory::copy_host_to_host(
      reinterpret_cast<StorageUnit *>(ptr_host), host_.data(), container_count);
  }
};

 

}   
