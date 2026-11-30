# Data source and licence

The data come from the [official Meituan INFORMS TSL Research Challenge repository](https://github.com/meituan/Meituan-INFORMS-TSL-Research-Challenge). They contain 654,343 dispatch-attempt records covering October 17–24, 2022.

The acquisition script uses `all_waybill_info_meituan_0322.csv.zip` at the fixed source commit `1f9b4288cee5a78d1e5da007fc306bbaa662fc6d`. The extracted CSV has 121,698,401 bytes and SHA-256:

```text
1d31aac21e17c11aec6ab0033d4040c03aea5bab1dfd60aa11e74d766bbd2c04
```

Run `python code/01_get_data.py` from the project root, or let `python code/run_all.py` obtain it automatically. To import an existing official ZIP or CSV offline, use `python code/01_get_data.py --input path/to/file`. The script checks size and SHA-256 and refuses to overwrite a mismatched file.

Field interpretation follows the [official data description](https://raw.githubusercontent.com/meituan/Meituan-INFORMS-TSL-Research-Challenge/1f9b4288cee5a78d1e5da007fc306bbaa662fc6d/TSL-Meituan%20challenge_background%20and%20data_20240321.pdf) and [supplement](https://raw.githubusercontent.com/meituan/Meituan-INFORMS-TSL-Research-Challenge/1f9b4288cee5a78d1e5da007fc306bbaa662fc6d/tsl_meituan_2024_data_report_20241015.pdf). Cleaning rules and feature definitions are documented in the paper and implemented in `code/02_prepare_data.py` and `code/common/data_preparation.py`.

The original terms in [license.txt](license.txt) specify CC BY-NC 4.0 and an additional notice against redistribution without permission. The repository therefore provides acquisition code and excludes raw and order-level derived data.

This research was supported by data provided by Meituan.
