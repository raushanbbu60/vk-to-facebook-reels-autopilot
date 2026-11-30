# How to Add More VK Creators & Facebook Pages

You do **not** need to edit any Python or workflow code to add more VK creators and Facebook Pages. Simply update two JSON secrets:

---

## 1. Update GitHub Secret: `ROUTES_JSON`

Go to **GitHub Repo → Settings → Secrets and variables → Actions → `ROUTES_JSON`** (or use `gh secret set ROUTES_JSON`) and paste a JSON array with one object per VK creator → Facebook Page pair:

```json
[
  {
    "name": "dom_na_lesnoy",
    "vk_target": "https://vk.com/dom_na_lesnoy",
    "vk_owner_id": -64249304,
    "fb_page_id": "YOUR_PAGE_1_ID",
    "fb_page_token": "YOUR_PAGE_1_ACCESS_TOKEN"
  },
  {
    "name": "second_creator",
    "vk_target": "https://vk.com/second_creator_handle",
    "vk_owner_id": -123456789,
    "fb_page_id": "YOUR_PAGE_2_ID",
    "fb_page_token": "YOUR_PAGE_2_ACCESS_TOKEN",
    "vk_token": "OPTIONAL_SEPARATE_VK_TOKEN_FOR_THIS_CREATOR"
  }
]
```

**Notes:**
- `name` must be unique per route (used as the key inside `posted_ids.json`).
- `vk_owner_id` is optional — if omitted, the script resolves `vk_target` automatically via VK API.
- `vk_token` is optional per route; if omitted, the global `VK_TOKEN` secret is used.

---

## 2. Update Cloudflare Worker Secret: `VK_ROUTES_JSON`

So the 1-minute Cloudflare watcher also monitors your new VK creators (no Facebook tokens needed on Cloudflare), update `VK_ROUTES_JSON` in `cloudflare-worker`:

```powershell
npx.cmd wrangler secret put VK_ROUTES_JSON
```

Paste:

```json
[
  {
    "name": "dom_na_lesnoy",
    "vk_owner_id": -64249304
  },
  {
    "name": "second_creator",
    "vk_owner_id": -123456789
  }
]
```

*(You can also include `"vk_token": "..."` inside a route object if you want a separate VK token for that creator.)*
