# VK → Facebook Reels Autopilot (24×7×365 Free Architecture)

Automated, multi-route pipeline that monitors VK communities/creators (Clips, Videos, and Photo Posts), applies subtle FFmpeg edits, generates Facebook-policy-safe English captions & hashtags via Gemini (with `deep-translator` fallback), and publishes directly to Facebook Pages via the Meta Graph API (`v25.0`).

- **1-Minute Trigger:** Cloudflare Worker (`cloudflare-worker/`) polls VK every minute (`* * * * *`) and triggers GitHub Actions immediately on new content.
- **Backup Cron + 365-Day Keep-Alive:** GitHub Actions runs a 30-minute safety-net schedule and auto-refreshes `.keepalive` if 45 days pass without a commit.
- **Multi-Page Ready:** Configure multiple VK creators and Facebook Pages via `ROUTES_JSON` without editing code. See [`HOW_TO_ADD_MORE_PAGES.md`](HOW_TO_ADD_MORE_PAGES.md).
