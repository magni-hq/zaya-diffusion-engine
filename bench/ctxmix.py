"""Context lengths of real serving batches, per number of active requests, for modal_apps/batched_check.py --timing
(each list is the median batch seen at that concurrency and size in a benchmark run)."""

from __future__ import annotations

MIXES = {
    "c8_n8": [299, 1449, 1903, 3067, 3141, 3150, 3165, 4049],
    "c32_n8": [3537, 3746, 3762, 4005, 4019, 4148, 4302, 4568],
    "c32_n13": [2992, 3284, 3301, 3363, 3392, 3524, 3600, 3692, 3764, 3835, 3928, 4049, 4082],
    "c128_n14": [3015, 3092, 3129, 3236, 3247, 3401, 3419, 3489, 3517, 3585, 3713, 3887, 4176, 4251],
    "c32_n16": [1708, 1839, 1939, 1982, 2057, 2162, 2214, 2308, 2347, 2393, 2394, 2438, 2456, 2721, 2765, 3001],
    "c128_n16": [2082, 2093, 2129, 2220, 2223, 2313, 2331, 2395, 2459, 2476, 2539, 2772, 2821, 2952, 3056, 7596],
    "c32_n24": [519, 738, 801, 864, 958, 988, 1031, 1079, 1112, 1222, 1237, 1263, 1294, 1324, 1493, 1600, 2127, 2763,
                4553, 4944, 6582, 7099, 8688, 17930],
    "c128_n24": [990, 1045, 1122, 1156, 1191, 1192, 1198, 1257, 1282, 1285, 1302, 1397, 1469, 1477, 1675, 1726, 2307,
                 3039, 5370, 6498, 6719, 7232, 8786, 18065],
}
BY_NB = {8: "c32_n8", 13: "c32_n13", 14: "c128_n14", 16: "c128_n16", 24: "c128_n24"}


def mix_for(nb: int) -> list[int]:
    """a real mix for nb live requests (nearest tabulated count, trimmed or cycled)"""
    k = BY_NB.get(nb) or BY_NB[min(BY_NB, key=lambda x: abs(x - nb))]
    m = MIXES[k]
    return [m[i % len(m)] for i in range(nb)]
