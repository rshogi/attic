//! The hashes and architecture strings of YaneuraOu's standard shapes.

// The standard shapes' hashes were read out of files YaneuraOu itself wrote —
// `external/kp256.zip` and `assets/eval/halfkp256/hao/nn.bin` — rather than
// derived from the C++ template parameters a second time. A mismatch here is
// only a warning, so a wrong constant would not fail: it would quietly print
// that every correct file is suspect.
//
// Note `AffineTransform[32<-512]` in the strings: a build with SSSE3 writes
// `AffineTransformSparseInput` there, and the hash is the same either way.
#[cfg(feature = "nnue_kp_256x2_32_32")]
pub(super) const NNUE_HASH_VALUE: u32 = 0x5C64_64A9;
#[cfg(feature = "nnue_kp_256x2_32_32")]
pub(super) const FT_HASH: u32 = 0x3F57_15FF;
#[cfg(feature = "nnue_kp_256x2_32_32")]
pub(super) const NET_HASH: u32 = 0x6333_7156;
#[cfg(feature = "nnue_kp_256x2_32_32")]
pub(super) const ARCH_STRING: &str = "Features=K+P[1710->256x2],Network=AffineTransform[1<-32](ClippedReLU[32](AffineTransform[32<-32](ClippedReLU[32](AffineTransform[32<-512](InputSlice[512(0:512)])))))";

// No released network has this shape, so these were not read out of a file.
// They follow from the three that were, each hash depending on one thing the
// shapes vary: the transformer's is the feature set's constant xor `2 · width`
// (KP256's `0x3F5715FF` gives `0x3F5716FF` at 128, as HalfKP's two agree), the
// dense stack's depends on the width it reads and not the features (HalfKP128's
// `0x63337136`), and the header's is their xor. Manaka's exporter writes the
// same numbers.
#[cfg(feature = "nnue_kp_128x2_32_32")]
pub(super) const NNUE_HASH_VALUE: u32 = 0x5C64_67C9;
#[cfg(feature = "nnue_kp_128x2_32_32")]
pub(super) const FT_HASH: u32 = 0x3F57_16FF;
#[cfg(feature = "nnue_kp_128x2_32_32")]
pub(super) const NET_HASH: u32 = 0x6333_7136;
#[cfg(feature = "nnue_kp_128x2_32_32")]
pub(super) const ARCH_STRING: &str = "Features=K+P[1710->128x2],Network=AffineTransform[1<-32](ClippedReLU[32](AffineTransform[32<-32](ClippedReLU[32](AffineTransform[32<-256](InputSlice[256(0:256)])))))";

#[cfg(feature = "nnue_halfkp_256x2_32_32")]
pub(super) const NNUE_HASH_VALUE: u32 = 0x3E5A_A6EE;
#[cfg(feature = "nnue_halfkp_256x2_32_32")]
pub(super) const FT_HASH: u32 = 0x5D69_D7B8;
#[cfg(feature = "nnue_halfkp_256x2_32_32")]
pub(super) const NET_HASH: u32 = 0x6333_7156;
#[cfg(feature = "nnue_halfkp_256x2_32_32")]
pub(super) const ARCH_STRING: &str = "Features=HalfKP(Friend)[125388->256x2],Network=AffineTransform[1<-32](ClippedReLU[32](AffineTransform[32<-32](ClippedReLU[32](AffineTransform[32<-512](InputSlice[512(0:512)])))))";

// The two files below were checked against the reference's own formulas: the
// feature-transformer hash is `0x5D69D5B8 ^ (2 * width)`, the network hash folds
// the layer widths into a chain, and the header hash is their xor. The hashes in
// `halfkp128/kiouai/nn.bin` and `halfkp768/aoba/nn.bin` come out as written here.
#[cfg(feature = "nnue_halfkp_128x2_32_32")]
pub(super) const NNUE_HASH_VALUE: u32 = 0x3E5A_A58E;
#[cfg(feature = "nnue_halfkp_128x2_32_32")]
pub(super) const FT_HASH: u32 = 0x5D69_D4B8;
#[cfg(feature = "nnue_halfkp_128x2_32_32")]
pub(super) const NET_HASH: u32 = 0x6333_7136;
#[cfg(feature = "nnue_halfkp_128x2_32_32")]
pub(super) const ARCH_STRING: &str = "Features=HalfKP(Friend)[125388->128x2],Network=AffineTransform[1<-32](ClippedReLU[32](AffineTransform[32<-32](ClippedReLU[32](AffineTransform[32<-256](InputSlice[256(0:256)])))))";

// The architecture string in AobaNNUE's file still says `256x2` and 256-wide
// layers, a leftover of the network it was trained from. It is read and never
// compared, so nothing here depends on it; the hashes and the size are what say
// 768x2-16-64.
#[cfg(feature = "nnue_halfkp_768x2_16_64")]
pub(super) const NNUE_HASH_VALUE: u32 = 0x3E5A_A222;
#[cfg(feature = "nnue_halfkp_768x2_16_64")]
pub(super) const FT_HASH: u32 = 0x5D69_D3B8;
#[cfg(feature = "nnue_halfkp_768x2_16_64")]
pub(super) const NET_HASH: u32 = 0x6333_719A;
#[cfg(feature = "nnue_halfkp_768x2_16_64")]
pub(super) const ARCH_STRING: &str = "Features=HalfKP(Friend)[125388->768x2],Network=AffineTransform[1<-64](ClippedReLU[64](AffineTransform[64<-16](ClippedReLU[16](AffineTransform[16<-1536](InputSlice[1536(0:1536)])))))";

// The three below were read out of their files, and agree with the same formulas.
#[cfg(feature = "nnue_halfkp_1024x2_8_32")]
pub(super) const NNUE_HASH_VALUE: u32 = 0x3E5A_B7EC;
#[cfg(feature = "nnue_halfkp_1024x2_8_32")]
pub(super) const FT_HASH: u32 = 0x5D69_DDB8;
#[cfg(feature = "nnue_halfkp_1024x2_8_32")]
pub(super) const NET_HASH: u32 = 0x6333_6A54;
#[cfg(feature = "nnue_halfkp_1024x2_8_32")]
pub(super) const ARCH_STRING: &str = "Features=HalfKP(Friend)[125388->1024x2],Network=AffineTransform[1<-32](ClippedReLU[32](AffineTransform[32<-8](ClippedReLU[8](AffineTransform[8<-2048](InputSlice[2048(0:2048)])))))";

#[cfg(feature = "nnue_halfkp_512x2_8_64")]
pub(super) const NNUE_HASH_VALUE: u32 = 0x3E5A_A71C;
#[cfg(feature = "nnue_halfkp_512x2_8_64")]
pub(super) const FT_HASH: u32 = 0x5D69_D1B8;
#[cfg(feature = "nnue_halfkp_512x2_8_64")]
pub(super) const NET_HASH: u32 = 0x6333_76A4;
#[cfg(feature = "nnue_halfkp_512x2_8_64")]
pub(super) const ARCH_STRING: &str = "Features=HalfKP(Friend)[125388->512x2],Network=AffineTransform[1<-64](ClippedReLU[64](AffineTransform[64<-8](ClippedReLU[8](AffineTransform[8<-1024](InputSlice[1024(0:1024)])))))";

// `HalfKPE9<kFriend>::HashValue` is `0x5D69D5B9 ^ 1`, HalfKP's own constant, so these hashes
// are the HalfKP 256 network's. The size of the file tells the two apart: a HalfKP 256 file
// is a ninth as long and ends early here.
#[cfg(feature = "nnue_halfkpe9")]
pub(super) const NNUE_HASH_VALUE: u32 = 0x3E5A_A6EE;
#[cfg(feature = "nnue_halfkpe9")]
pub(super) const FT_HASH: u32 = 0x5D69_D7B8;
#[cfg(feature = "nnue_halfkpe9")]
pub(super) const NET_HASH: u32 = 0x6333_7156;
#[cfg(feature = "nnue_halfkpe9")]
pub(super) const ARCH_STRING: &str = "Features=HalfKPE9(Friend)[1128492->256x2],Network=AffineTransform[1<-32](ClippedReLU[32](AffineTransform[32<-32](ClippedReLU[32](AffineTransform[32<-512](InputSlice[512(0:512)])))))";
