// SPDX-License-Identifier: LGPL-3.0-or-later
// The small decimal entries (core/radix/decimal.hpp; libsbn v3 src/kernels/x86v4ifma/decimal_small.cpp).
#include "core/radix/decimal.hpp"
#include "core/radix/avx512/decimal_words.hpp"
#include "common/check.hpp"

namespace sbn4::core::radix {
namespace {
namespace d = tiny_decimal;
inline void domain(size_t n) noexcept { SBN4_REQUIRE(n && n <= decimal_small_limbs, "decimal small: 1..8 limbs"); }
// Keep the bounded multiword frames out of ordinary u64/u128 C calls too;
// ThinLTO is an optional further improvement, not required for this property.
[[gnu::noinline]] char *write_multiple(char *out,const uint64_t *in,size_t n){
    uint64_t work[decimal_small_limbs],chunks[2*decimal_small_limbs];
    return d::write_words<19>(out,in,n,work,chunks);
}
[[gnu::noinline]] decimal_status read_multiple(uint64_t *out,size_t n,const char *in,size_t count){
    uint64_t work[decimal_small_limbs];return d::read_words(out,n,in,count,work);
}
[[gnu::noinline]] char *write_fraction_multiple(char *out,const uint64_t *in,size_t n,size_t count){
    uint64_t work[decimal_small_limbs];return d::write_fraction_words<19>(out,in,n,count,work);
}
[[gnu::noinline]] decimal_status read_fraction_multiple(uint64_t *out,size_t n,const char *in,size_t count){
    alignas(64) uint64_t work[decimal_fraction_read_limbs];
    return d::read_fraction_words<19>(out,n,in,count,work);
}
}  // namespace
char *decimal_write_u64(char *out,uint64_t value) noexcept {return d::write64(out,value);}
char *decimal_write_u128(char *out,u128pair value) noexcept {return d::write128(out,value);}
decimal_status decimal_read_u64(uint64_t *out,const char *p,size_t n) noexcept {return d::read64(out,p,n);}
decimal_status decimal_read_u128(u128pair *out,const char *p,size_t n) noexcept {return d::read128(out,p,n);}
char *decimal_write_small(char *out,const uint64_t *in,size_t n) noexcept {
    domain(n);
    if(n==1)return d::write64(out,in[0]);
    if(n==2)return d::write128(out,{in[0],in[1]});
    return write_multiple(out,in,n);
}
decimal_status decimal_read_small(uint64_t *out,size_t n,const char *in,size_t count) noexcept {
    domain(n);
    if(n==1)return d::read64(out,in,count);
    if(n==2){u128pair v;const auto status=d::read128(&v,in,count);if(status==decimal_status::ok)memcpy(out,&v,16);return status;}
    return read_multiple(out,n,in,count);
}
char *decimal_write_fraction(char *out,const uint64_t *in,size_t n,size_t count) noexcept {
    domain(n);
    if(n==1)return d::write_fraction_fixed<1>(out,in,count);
    if(n==2)return d::write_fraction_fixed<2>(out,in,count);
    return write_fraction_multiple(out,in,n,count);
}
decimal_status decimal_read_fraction(uint64_t *out,size_t n,const char *in,size_t count) noexcept {
    domain(n);
    if(n==1)return d::read_fraction_fixed<1>(out,in,count);
    if(n==2)return d::read_fraction_fixed<2>(out,in,count);
    return read_fraction_multiple(out,n,in,count);
}
size_t decimal_write_padded(uint8_t *output,size_t width,const uint64_t *in,size_t n) noexcept {
    uint64_t work[decimal_write_limbs],chunks[2*decimal_write_limbs];auto *out=reinterpret_cast<char*>(output);
    const size_t used=size_t(d::write_words<19>(out,in,n,work,chunks)-out),first=width-used;
    memmove(out+first,out,used);memset(out,'0',first);return used==1&&out[first]=='0'?width:first;
}
void decimal_fraction_write(uint8_t *out,size_t count,const uint64_t *in,size_t n) noexcept {
    auto *text=reinterpret_cast<char*>(out);
    if(n==1){d::write_fraction_fixed<1>(text,in,count);return;}
    if(n==2){d::write_fraction_fixed<2>(text,in,count);return;}
    uint64_t work[decimal_fraction_write_limbs];d::write_fraction_words<19>(text,in,n,count,work);
}
bool decimal_fraction_read(uint64_t *out,size_t n,const uint8_t *in,size_t count) noexcept {
    auto *text=reinterpret_cast<const char*>(in);
    if(n==1)return d::read_fraction_fixed<1>(out,text,count)==decimal_status::ok;
    if(n==2)return d::read_fraction_fixed<2>(out,text,count)==decimal_status::ok;
    return read_fraction_multiple(out,n,text,count)==decimal_status::ok;
}
}
