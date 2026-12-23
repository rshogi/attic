# Expands matrix.json into the CI and deployment job matrices:
#   jq -c -f .github/matrix.jq .github/matrix.json
# A null `release` or `wasm` name means the network is not built there.
.networks as $networks
| .parity as $parity
| ($networks[] | select(.ci == $parity.network).feature) as $parity_feature
| [$networks[] | {name: .ci, args: "--features \(.feature)"}] as $rows
| "--no-default-features --features \($parity_feature),\($parity.extra_feature)" as $parity_args
| {
    clippy: {include: ($rows + [{name: $parity.name, args: $parity_args}])},
    # Parity tests search millions of nodes, so they need the optimized profile.
    test: {include: ($rows + [{name: $parity.name, args: "--profile \($parity.test_profile) \($parity_args)"}])},
    native: {
      net: [$networks[] | select(.release) | {name: .release, feature}],
      platform: [.platforms[].platform],
      include: .platforms
    },
    wasm: {variant: [$networks[].wasm | values]}
  }
