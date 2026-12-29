// Short name and Cargo feature, shared by xtask and the USI tests.
const PARITY_POSITIONS: usize = 128;

parity_shapes! {
    "kp256" => "nnue_kp_256x2_32_32",
    "kp128" => "nnue_kp_128x2_32_32",
    "halfkp128" => "nnue_halfkp_128x2_32_32",
    "halfkp256" => "nnue_halfkp_256x2_32_32",
    "halfkp768" => "nnue_halfkp_768x2_16_64",
    "halfkp1024" => "nnue_halfkp_1024x2_8_32",
    "halfkp512" => "nnue_halfkp_512x2_8_64",
    "halfkpe9" => "nnue_halfkpe9_256x2_32_32",
    "sfnn1024" => "sfnn_halfkahm2_1024_15_64_progress8kpabs",
    "sfnn1536" => "sfnn_halfkahm2_1536_15_32_k3k3",
    "sfnn2304" => "sfnn_halfkahm2_2304_15_64_progress8ek",
    "ka2048" => "sfnn_ka2_2048_8_64_progress8x",
    "ka4096" => "sfnn_ka2_4096_8_64_progress8x",
}
