// polyfhe: makes keys, encrypts one input, decrypts one result. It cannot evaluate a model.
#include <sys/stat.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "openfhe.h"

#include "ciphertext-ser.h"
#include "cryptocontext-ser.h"
#include "key/key-ser.h"
#include "scheme/ckksrns/ckksrns-ser.h"

using namespace lbcrypto;
using CC = CryptoContext<DCRTPoly>;
using CT = Ciphertext<DCRTPoly>;
namespace fs = std::filesystem;

namespace {

constexpr uint32_t kSlots = 1 << 13;
constexpr uint32_t kBaby = 32;

struct ParamSet {
    const char* id;
    SecurityLevel level;
    uint32_t ring;
};

constexpr ParamSet kSets[] = {
    {"q128", HEStd_128_quantum, 1 << 14},
    {"q192", HEStd_192_quantum, 1 << 15},
    {"q256", HEStd_256_quantum, 1 << 15},
};

struct Layout {
    uint32_t depth = 4;
    uint32_t D = 0, H = 0, O = 0, d_embed = 0, d_cov = 0;
    std::string contract;
    bool has_year_max = false, has_hinges = false;
    double year_max = 0;
    uint32_t year_slot = 0, year_hinge_slot = 0;
    std::vector<double> year_knots;
};

Layout load_layout(const fs::path& path) {
    Layout l;
    std::ifstream f(path);
    std::string line, tok;
    if (!std::getline(f, line)) throw std::runtime_error("cannot read the layout");
    if (line.rfind("v2 ", 0) == 0) {
        l.depth = 3;
        line.erase(0, 3);
    }
    std::istringstream ts(line);
    if (!(ts >> l.D >> l.H >> l.O >> l.d_embed >> l.d_cov)) throw std::runtime_error("unknown layout");
    while (ts >> tok) {
        const auto eq = tok.find('=');
        if (eq == std::string::npos) throw std::runtime_error("malformed layout token " + tok);
        const std::string k = tok.substr(0, eq), v = tok.substr(eq + 1);
        if (k == "contract") {
            l.contract = v;
        } else if (k == "year_max") {
            l.year_max = std::stod(v);
            l.has_year_max = true;
        } else if (k == "year_slot") {
            l.year_slot = uint32_t(std::stoul(v));
        } else if (k == "year_hinge_slot") {
            l.year_hinge_slot = uint32_t(std::stoul(v));
            l.has_hinges = true;
        } else if (k == "year_knots") {
            std::istringstream ks(v);
            for (std::string kv; std::getline(ks, kv, ',');) l.year_knots.push_back(std::stod(kv));
        }
    }
    if (!l.D || !l.H || !l.O || kSlots % l.D || kSlots % l.H || l.H % l.O || l.H < l.D ||
        uint64_t(l.d_embed) + l.d_cov > l.D)
        throw std::runtime_error("the layout does not fit the slots");
    return l;
}

void check_year(const Layout& l, const std::vector<double>& x) {
    if (!l.has_year_max) return;
    constexpr double tol = 1e-6;
    const size_t used = size_t(l.d_embed) + l.d_cov;
    if (l.year_slot >= used) throw std::runtime_error("year outside the input");
    const double ys = x[l.year_slot], year = ys * 50.0 + 2000.0;
    if (ys > (l.year_max - 2000.0) / 50.0 + tol) throw std::runtime_error("year above the model's limit");
    if (!l.has_hinges) return;
    if (l.year_hinge_slot + l.year_knots.size() > used) throw std::runtime_error("year hinges outside the input");
    for (size_t j = 0; j < l.year_knots.size(); ++j)
        if (std::abs(x[l.year_hinge_slot + j] - std::max(0.0, year - l.year_knots[j]) / 50.0) > tol)
            throw std::runtime_error("year hinges do not match the year");
}

std::vector<int32_t> rotations(const Layout& l) {
    std::vector<int32_t> r;
    for (uint32_t b = 1; b < kBaby; ++b) r.push_back(int32_t(b));
    for (uint32_t g = kBaby; g < std::max(l.D, l.O); g += kBaby) r.push_back(int32_t(g));
    for (uint32_t s = l.H; s < kSlots; s <<= 1) r.push_back(-int32_t(s));
    for (uint32_t s = l.H / 2; s >= l.O && s > 0; s >>= 1) r.push_back(int32_t(s));
    return r;
}

const ParamSet& param_set(const std::string& id) {
    for (const auto& s : kSets)
        if (id == s.id) return s;
    throw std::runtime_error("unknown parameter set " + id);
}

CC make_context(uint32_t depth, const ParamSet& set) {
    CCParams<CryptoContextCKKSRNS> p;
    p.SetMultiplicativeDepth(depth);
    p.SetScalingModSize(45);
    p.SetFirstModSize(60);
    p.SetRingDim(set.ring);
    p.SetBatchSize(kSlots);
    p.SetScalingTechnique(FIXEDMANUAL);
    p.SetSecurityLevel(set.level);
    auto cc = GenCryptoContext(p);
    if (cc->GetRingDimension() != set.ring) throw std::runtime_error("the parameter set was not honoured");
    cc->Enable(PKE);
    cc->Enable(KEYSWITCH);
    cc->Enable(LEVELEDSHE);
    return cc;
}

template <class T>
void save(const fs::path& path, const T& obj) {
    if (!Serial::SerializeToFile(path.string(), obj, SerType::BINARY))
        throw std::runtime_error("cannot write " + path.string());
}

template <class T>
T load(const fs::path& path) {
    T obj;
    if (!Serial::DeserializeFromFile(path.string(), obj, SerType::BINARY))
        throw std::runtime_error("cannot read " + path.string());
    return obj;
}

void keygen(const fs::path& layout, const fs::path& client, const fs::path& server, const std::string& set) {
    const auto l = load_layout(layout);
    fs::create_directories(client);
    fs::create_directories(server);
    if (fs::equivalent(client, server)) throw std::runtime_error("client and server directories must differ");
    auto cc = make_context(l.depth, param_set(set));
    auto kp = cc->KeyGen();
    cc->EvalMultKeyGen(kp.secretKey);
    cc->EvalRotateKeyGen(kp.secretKey, rotations(l));
    save(client / "cc.bin", cc);
    save(client / "public.key", kp.publicKey);
    save(client / "secret.key", kp.secretKey);
    fs::copy_file(layout, client / "layout.txt", fs::copy_options::overwrite_existing);
    save(server / "cc.bin", cc);
    std::ofstream m(server / "mult.key", std::ios::binary), r(server / "rot.key", std::ios::binary);
    const bool ok = cc->SerializeEvalMultKey(m, SerType::BINARY) &&
                    cc->SerializeEvalAutomorphismKey(r, SerType::BINARY);
    m.close();
    r.close();
    if (!ok || !m || !r) throw std::runtime_error("cannot write the evaluation keys");
}

void encrypt(const fs::path& client, const fs::path& in, const fs::path& out, const std::string& contract) {
    const auto l = load_layout(client / "layout.txt");
    if (l.contract != contract) throw std::runtime_error("the layout and the model disagree on the input rules");
    const auto bytes = fs::file_size(in);
    std::vector<double> x(bytes / sizeof(double));
    if (bytes % sizeof(double) || (x.size() != l.d_embed + l.d_cov && x.size() != l.D))
        throw std::runtime_error("the input has the wrong size");
    std::ifstream f(in, std::ios::binary);
    if (!f.read(reinterpret_cast<char*>(x.data()), std::streamsize(bytes)))
        throw std::runtime_error("cannot read the input");
    if (!std::all_of(x.begin(), x.end(), [](double v) { return std::isfinite(v); }))
        throw std::runtime_error("the input is not finite");
    check_year(l, x);
    std::vector<double> slots(kSlots);
    for (uint32_t j = 0; j < kSlots; ++j) slots[j] = j % l.D < x.size() ? x[j % l.D] : 0.0;
    auto cc = load<CC>(client / "cc.bin");
    auto pk = load<PublicKey<DCRTPoly>>(client / "public.key");
    save(out, cc->Encrypt(pk, cc->MakeCKKSPackedPlaintext(slots, 1, 0, nullptr, kSlots)));
}

void decrypt(const fs::path& client, const fs::path& in, const fs::path& out) {
    const auto l = load_layout(client / "layout.txt");
    auto cc = load<CC>(client / "cc.bin");
    auto sk = load<PrivateKey<DCRTPoly>>(client / "secret.key");
    Plaintext pt;
    if (!cc->Decrypt(sk, load<CT>(in), &pt).isValid) throw std::runtime_error("decryption failed");
    pt->SetLength(l.O);
    const auto y = pt->GetRealPackedValue();
    std::ofstream f(out, std::ios::binary);
    f.write(reinterpret_cast<const char*>(y.data()), std::streamsize(y.size() * sizeof(double)));
    f.close();
    if (!f) throw std::runtime_error("cannot write the result");
}

}  // namespace

int main(int argc, char** argv) {
    ::umask(0077);
    const std::vector<std::string> a(argv + 1, argv + argc);
    try {
        if (a.size() == 5 && a[0] == "keygen") {
            keygen(a[1], a[2], a[3], a[4]);
        } else if ((a.size() == 4 || a.size() == 5) && a[0] == "encrypt") {
            encrypt(a[1], a[2], a[3], a.size() == 5 ? a[4] : "");
        } else if (a.size() == 4 && a[0] == "decrypt") {
            decrypt(a[1], a[2], a[3]);
        } else {
            std::fprintf(stderr,
                         "usage: polyfhe keygen <layout> <client dir> <server dir> <q128|q192|q256>\n"
                         "       polyfhe encrypt <client dir> <input> <ciphertext> [input rules]\n"
                         "       polyfhe decrypt <client dir> <ciphertext> <output>\n");
            return 2;
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
