// SPDX-License-Identifier: LGPL-3.0-or-later
// Reference digests of the constants (contract 04 "常数"): written by tools/refs/constant_digests.py from MPFR 4.2.2,
// an independent implementation (correctly rounded constants). Each: SHA-256 of "<integer>.<the first D fraction
// digits>" (truncated, no newline) and the last 20 of those digits. Test data; regenerate with the tool.
#pragma once
#include <cstdint>

namespace constant_refs {
struct digest {
    const char *name;      // the constant
    const char *source;    // the library's: "id:<constant_id>" or "log:<n>"
    const char *integer;   // the integer part
    uint64_t digits;       // D
    const char *sha256;    // of "<integer>.<D fraction digits>"
    const char *tail;      // fraction digits D - 19 .. D
};
inline constexpr digest digests[] = {
    {"pi", "id:pi", "3", 100000, "6fba00bd4d732bf518635d1e28e5292c8db6ee4c26285fe43d5ae9d104655cd9", "67420805655493624646"},
    {"e", "id:e", "2", 100000, "e810dbb99e86a8f1a5ccd591c3e704de4987b4d28ca21e8633065e966dcbd1d9", "54291079721004271658"},
    {"log2", "id:log2", "0", 100000, "46f998bfd7dcf8942e0b71ec7dbef57061ea64cc6585f7eb9a65a98016853bc1", "02205469487696859273"},
    {"zeta3", "id:zeta3", "1", 100000, "351a02f619d69c03d9bea9f79e446fbded4ead70613a59cc05295f24ca12c4c3", "10581654605937250931"},
    {"catalan", "id:catalan", "0", 100000, "8f191e0d9b0621b35e0f692150ed98349c7823c61a0819c45e73c69dc091a121", "42431377708605391277"},
    {"gamma", "id:gamma", "0", 100000, "0a85d922c23f968622a46caa55480641e9e8f73d24128455f6ead7d60cc4b5d5", "56340316331811093897"},
    {"log3", "log:3", "1", 100000, "6ad71264e5df7cac74ef3391816b11cddf0d0de8dff2bc75da4d465640fbefff", "73141693325583635420"},
    {"log10", "log:10", "2", 100000, "4be0928323f25af510817f4646531dd295800010680c71c8229eb159f2f5d4f4", "97134464580572048666"},
    {"log1009", "log:1009", "6", 100000, "bc956d62dd975f2ba0a9de67599b22a90c91c7c06c8910a7229543f1b18e1d9a", "30592143658985314446"},
    {"log_m61", "log:2305843009213693951", "42", 100000, "93a930a77beff51a9d0be76b3394fc09f50e55f6a74c7f2ae596caaf6641f729", "74010811289648265290"},
    {"pi", "id:pi", "3", 1000000, "dd382ef6a0c1e8d920fb72f482d74826251ab97709520bc24f913cd8eb5fc839", "22090106105779458151"},
    {"e", "id:e", "2", 1000000, "3fe3a17684179b014635fa1454f2f956b91b9c3bb2a926bbf7510a5e17ff3baf", "13798176447694228188"},
    {"log2", "id:log2", "0", 1000000, "6fc9ea40efae9253a9658fec03d149fbdd485ada255d77d89886a9584aa26efc", "18380153906808836541"},
    {"zeta3", "id:zeta3", "1", 1000000, "2e5233fb7f005ddf41de7ac85f5ca32cc56d41896e16ce2630822d289827624c", "33964103019345707332"},
    {"catalan", "id:catalan", "0", 1000000, "a654a2b4bf2747c885fffb57d16eca4d11ab0b7969afa76d36e8f31b8dacec40", "76634880952596534797"},
    {"gamma", "id:gamma", "0", 1000000, "98b1f7b13e7b4f4d6847e35ae9d6055d10cf1a462e819675f1d4910776404d16", "91148687139175027262"},
    {"log3", "log:3", "1", 1000000, "f853c1e9542b86041c83bf735a393c9ea30cd61776fb4e88dce6a9cd7b9bc752", "99292978471809973791"},
    {"log10", "log:10", "2", 1000000, "245e4a7716404b11b4d4be9b136375c4ac0dcd1f622b2e2cae0b595af1195d1d", "79571345539665379150"},
    {"log1009", "log:1009", "6", 1000000, "cc49a90eb7407886cf92a9833ac3e83822e69a693f9e82a3cdf8ec1f7f50b41d", "99157237490667254400"},
    {"log_m61", "log:2305843009213693951", "42", 1000000, "b8c356099cfc79cb3b9f31f093e4d2ed82ff2101181140c0b71556265aa09e5b", "21670570636865309625"},
};
}  // namespace constant_refs
