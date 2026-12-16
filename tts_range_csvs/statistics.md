# TTS Release-Range Subset Statistics

The counts below exclude the CSV header row. Percentages are calculated within each generated subset after excluding the specified validation and test datasets.

| Release range | Total samples | Bona fide | Bona fide (%) | Spoof | Spoof (%) |
|---|---:|---:|---:|---:|---:|
| 1984–2020 | 2,752,343 | 818,176 | 29.73% | 1,934,167 | 70.27% |
| 1984–2021 | 4,349,967 | 818,176 | 18.81% | 3,531,791 | 81.19% |
| 1984–2022 | 5,155,811 | 978,832 | 18.99% | 4,176,979 | 81.01% |
| 1984–2023 | 6,252,728 | 979,460 | 15.66% | 5,273,268 | 84.34% |
| 1984–2024 | 8,641,820 | 979,460 | 11.33% | 7,662,360 | 88.67% |
| 1984–2025 | 8,832,417 | 979,460 | 11.09% | 7,852,957 | 88.91% |

## Notes

- `Total samples` is the number of data rows in the corresponding CSV.
- Percentages use the total samples in that range as the denominator.
- The release-range subsets are cumulative.
- Bona fide samples are included whenever their non-excluded source dataset has an eligible spoof system.
