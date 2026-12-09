# 本機連線憑證

本專案使用工作站目前桌面使用者的 Secret Service 鑰匙圈保存本機憑證。Git 只記錄查找屬性；密碼保存在鑰匙圈的 secret 欄位，不放入程式、環境變數、命令列參數或操作紀錄。

所有項目共用下列屬性：

| 屬性 | 值 |
|---|---|
| `application` | `codex-openarm` |
| `project` | `social-safety-decision` |

用 `host` 選取目標：

| `host` | 使用者提供的帳號 | 狀態 |
|---|---|---|
| `workstation` | `david` | 已保存；不代表 sudo 驗證成功 |
| `tidybot_openarm` | `hrclab` | 已保存；SSH 連線仍優先使用本機別名與金鑰 |
| `thor-candidate-1` | `hrc` | 使用者提供的第一組候選，未驗證 |
| `thor-candidate-2` | `hrc` | 使用者提供的第二組候選，未驗證 |

只有確實需要密碼且操作已獲授權時才取用。以下範例使用工作站既有的 Python `secretstorage`，在記憶體中取得 bytes；不要列印回傳值，也不要把它寫入檔案或傳給命令列參數。

```python
import secretstorage

bus = secretstorage.dbus_init()
collection = secretstorage.get_default_collection(bus)
if collection.is_locked():
    raise RuntimeError("請先在桌面解鎖登入鑰匙圈")
items = collection.search_items({
    "application": "codex-openarm",
    "project": "social-safety-decision",
    "host": "workstation",
})
if len(items) != 1:
    raise RuntimeError("憑證不存在或有重複項目，請核對鑰匙圈")
password = items[0].get_secret()
# Hand bytes directly to the authorized operation's protected stdin/API.
```

這些紀錄只存在於目前工作站的桌面鑰匙圈，乾淨 checkout 或其他主機不會取得憑證。新增或更新候選後，仍需以實際認證結果判定可用性。
