// p(10^e) on a team, then decimal, checked against Fungrim's 50 leading digits and digit count (and for 10^20 the
// 2014 record's first/last 100 digits and residues mod primes <= 997). Built in build/scratch, the binary not kept.
#include "partitions/pn.hpp"
#include "plan/radix.hpp"
#include "team/team.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/mman.h>
#include <vector>
using namespace sbn4;
using namespace sbn4::partitions;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
struct mapping {
    void *p = nullptr; size_t n = 0;
    explicit mapping(size_t bytes) : n((bytes + 4095) & ~size_t(4095)) {
        p = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) { std::perror("mmap"); std::exit(1); }
    }
    ~mapping() { munmap(p, n); }
};
struct ref { int e; const char *m50; uint64_t exp10; };
static const ref fungrim[] = {   // https://fungrim.org/entry/9933df/ (MIT): p(10^e) = m50 x 10^exp10
    {12, "61290009628366844179973253747618396500221302871150", 1113995},
    {13, "57144146870758614917950406422638086360770375255550", 3522790},
    {14, "27509605970815655120620992887934278296645559629575", 11140071},
    {15, "13655377298964220782966300424326842827176530525453", 35228030},
    {16, "91291313906814503700935608040674225211147823841734", 111400845},
    {17, "82913007910135095775713801190603101231989771169282", 352280441},
    {18, "14787003107715742179708592460012268624667759844895", 1114008609},
    {19, "56469284039962075996762611156427010823552403269436", 3522804577},
    {20, "18381765083448826436460575151963949703661288601871", 11140086259},
};
// fredrikj.net/blog/2014/03/new-partition-function-record/: p(10^20)
static const char *p20_first = "1838176508344882643646057515196394970366128860187133818794921830680916179355851922605087258953579721";
static const char *p20_last = "9597661250174602479861524302262001955970770703287582462984472325700899198905833521126231756788091448";
static const unsigned p20_res[][2] = {{2,0},{3,0},{5,3},{7,3},{11,10},{13,7},{17,1},{19,9},{23,22},{29,25},{31,26},{37,14},{41,19},{43,38},{47,7},{53,10},{59,6},{61,36},{67,62},{71,53},{73,29},{79,23},{83,63},{89,51},{97,79},{101,52},{103,9},{107,64},{109,43},{113,81},{127,9},{131,96},{137,21},{139,132},{149,132},{151,11},{157,123},{163,129},{167,42},{173,8},{179,161},{181,173},{191,162},{193,106},{197,66},{199,40},{211,24},{223,181},{227,20},{229,111},{233,85},{239,8},{241,7},{251,25},{257,33},{263,202},{269,222},{271,100},{277,264},{281,176},{283,109},{293,190},{307,277},{311,308},{313,217},{317,248},{331,16},{337,233},{347,56},{349,342},{353,79},{359,146},{367,6},{373,294},{379,44},{383,362},{389,103},{397,49},{401,80},{409,63},{419,65},{421,320},{431,318},{433,295},{439,401},{443,54},{449,394},{457,99},{461,281},{463,43},{467,18},{479,273},{487,372},{491,392},{499,453},{503,362},{509,483},{521,30},{523,219},{541,527},{547,254},{557,213},{563,499},{569,420},{571,358},{577,174},{587,332},{593,228},{599,573},{601,334},{607,533},{613,352},{617,263},{619,226},{631,88},{641,361},{643,201},{647,126},{653,520},{659,614},{661,178},{673,171},{677,274},{683,532},{691,58},{701,286},{709,601},{719,716},{727,489},{733,546},{739,610},{743,707},{751,690},{757,495},{761,71},{769,385},{773,237},{787,602},{797,590},{809,293},{811,668},{821,258},{823,394},{827,801},{829,642},{839,288},{853,750},{857,51},{859,730},{863,312},{877,801},{881,335},{883,120},{887,232},{907,355},{911,728},{919,145},{929,15},{937,154},{941,859},{947,186},{953,311},{967,455},{971,872},{977,963},{983,93},{991,572},{997,152}};

static unsigned residue(const uint64_t *d, size_t n, unsigned q) {
    unsigned __int128 r = 0;
    for (size_t i = n; i-- > 0;) r = ((r << 64) | d[i]) % q;
    return unsigned(r);
}

int main(int argc, char **argv) {
    const int e10 = argc > 1 ? atoi(argv[1]) : 16;
    const unsigned W = argc > 2 ? unsigned(atoi(argv[2])) : 16;
    const double limit_gb = argc > 3 ? atof(argv[3]) : 0;
    u128 n = 1;
    for (int i = 0; i < e10; ++i) n *= 10;
    std::vector<int> cpus = {12, 13, 14, 15, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 6, 7};
    team_options o; o.cpus = cpus.data(); o.width = W;
    std::vector<uint8_t> store(team_storage_bytes(o));
    team *t = nullptr;
    if (W > 1 && !team_prepare(&t, o, store.data(), store.size()).ok()) { std::puts("team"); return 1; }
    pn_limits lim; lim.threads = W; lim.memory_bytes = uint64_t(limit_gb * 1e9);
    pn_plan p;
    double t0 = now();
    status s = pn_query(n, lim, p);
    const double tq = now() - t0;
    if (!s.ok()) { std::printf("10^%d: query code %d value %u needed %.1f GB\n", e10, int(s.c), s.value, s.needed / 1e9); return 1; }
    std::printf("10^%d W%u: query %.2f s, quote %.2f GB (%.1f V), N %llu, kbt %llu, kb %llu, limbs %llu, threads %u\n", e10, W, tq,
                p.frame_bytes / 1e9, double(p.frame_bytes) / (8.0 * double(p.limbs)), (unsigned long long)p.N,
                (unsigned long long)p.kbt, (unsigned long long)p.kb, (unsigned long long)p.limbs, p.threads);
    std::fflush(stdout);
    std::vector<uint64_t> out(p.limbs);
    pn_report rep{};
    {
        mapping m(p.frame_bytes + 4096);
        frame f(m.p, p.frame_bytes);
        t0 = now();
        s = pn_execute(p, exec{f, team_view{t, 0, W}}, out.data(), rep);
        const double tx = now() - t0;
        std::printf("  execute %.1f s (%s): shared %.1f s (pi %.1f s), large terms %.1f s, ranks %.1f s; peak %.2f GB / quote %.2f GB; "
                    "distance %.3g radius %.3g, %llu nonzero terms\n",
                    tx, s.ok() ? "ok" : "INTEGRITY", rep.ns_shared * 1e-9, rep.ns_pi * 1e-9, rep.ns_big * 1e-9, rep.ns_rest * 1e-9,
                    f.peak() / 1e9, p.frame_bytes / 1e9, double(rep.distance), double(rep.radius), (unsigned long long)rep.terms_nonzero);
        std::fflush(stdout);
    }
    const size_t nl = rep.limbs;
    // decimal
    plan::format_shape fs; fs.base = 10; fs.limbs = nl; fs.exponent = 0;
    plan::format_plan fp;
    static const uint8_t alpha[10] = {0x30, 0x31, 0x32, 0x33, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39};
    s = plan::format_query(fs, alpha, plan::mul_limits{0, W}, fp);
    if (!s.ok()) { std::printf("  format query code %d value %u\n", int(s.c), s.value); return 1; }
    std::string digits;
    {
        mapping m(fp.frame_bytes + 4096), dm(fp.layout.bytes + 64);
        frame f(m.p, fp.frame_bytes);
        t0 = now();
        const plan::format_result r = plan::format_execute(fp, exec{f, team_view{t, 0, W}}, static_cast<uint8_t *>(dm.p), out.data());
        const double tf = now() - t0;
        const char *dp = static_cast<const char *>(dm.p) + r.integer_first;
        const size_t nd = fp.layout.integer_digits - r.integer_first;
        std::printf("  decimal %.1f s: %zu digits (frame %.2f GB)\n", tf, nd, fp.frame_bytes / 1e9);
        digits.assign(dp, 0);
        bool lead = false, cnt = false;
        for (const ref &rf : fungrim)
            if (rf.e == e10) {
                lead = nd >= 50 && !std::memcmp(dp, rf.m50, 49);   // (the 50th digit of Fungrim's is rounded)
                cnt = nd == rf.exp10 + 1;
                std::printf("  Fungrim: leading 49 digits %s, digit count %s (%llu)\n", lead ? "match" : "DIFFER", cnt ? "matches" : "DIFFERS",
                            (unsigned long long)(rf.exp10 + 1));
            }
        std::printf("  first 30: %.30s  last 30: %.30s\n", dp, dp + nd - 30);
        if (e10 == 20) {
            const bool f100 = !std::memcmp(dp, p20_first, 100), l100 = !std::memcmp(dp + nd - 100, p20_last, 100);
            std::printf("  2014 record: first 100 %s, last 100 %s\n", f100 ? "match" : "DIFFER", l100 ? "match" : "DIFFER");
        }
    }
    if (e10 == 20) {
        unsigned bad = 0;
        for (const auto &pr : p20_res) bad += residue(out.data(), nl, pr[0]) != pr[1];
        std::printf("  2014 record: residues mod the %zu primes <= 997: %u differ\n", sizeof p20_res / sizeof p20_res[0], bad);
    }
    std::printf("  residues mod 1000003, 998244353: %u %u\n", residue(out.data(), nl, 1000003), residue(out.data(), nl, 998244353));
    if (t) team_destroy(t);
}
