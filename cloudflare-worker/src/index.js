const VK_API_VERSION = "5.199";

async function vkGet(method, params, vkToken) {
  const url = new URL(`https://api.vk.com/method/${method}`);
  for (const [k, v] of Object.entries(params)) {
    if (v !== undefined && v !== null) {
      url.searchParams.set(k, String(v));
    }
  }
  url.searchParams.set("access_token", vkToken);
  url.searchParams.set("v", VK_API_VERSION);

  const resp = await fetch(url.toString(), { method: "GET" });
  if (!resp.ok) {
    throw new Error(`VK HTTP ${resp.status}`);
  }
  const data = await resp.json();
  if (data.error) {
    throw new Error(`VK API ${method} error ${data.error.error_code}: ${data.error.error_msg}`);
  }
  return data.response || {};
}

async function fetchLatestId(route, vkToken) {
  const oid = String(route.vk_owner_id);
  const candidates = [];

  const wall = await vkGet("wall.get", { owner_id: oid, count: 10 }, vkToken);
  for (const post of wall.items || []) {
    const attachments = post.attachments || [];
    let hasVideo = false;
    let hasPhoto = false;
    for (const att of attachments) {
      if ((att.type === "video" || att.type === "clip") && att[att.type]) {
        const v = att[att.type];
        candidates.push({
          id: `${v.owner_id}_${v.id}`,
          date: Number(v.date || post.date || 0),
        });
        hasVideo = true;
      } else if (att.type === "photo") {
        hasPhoto = true;
      }
    }
    if (!hasVideo && hasPhoto && post.id !== undefined) {
      candidates.push({
        id: `wall_${oid}_${post.id}`,
        date: Number(post.date || 0),
      });
    }
  }

  try {
    const vids = await vkGet("video.get", { owner_id: oid, count: 5 }, vkToken);
    for (const v of vids.items || []) {
      candidates.push({
        id: `${v.owner_id}_${v.id}`,
        date: Number(v.date || 0),
      });
    }
  } catch (err) {
    console.warn(`[${route.name}] video.get skipped: ${err.message}`);
  }

  if (candidates.length === 0) {
    return null;
  }
  candidates.sort((a, b) => a.date - b.date);
  return candidates[candidates.length - 1].id;
}

async function triggerGithubWorkflow(env) {
  const url = `https://api.github.com/repos/${env.GITHUB_OWNER}/${env.GITHUB_REPO}/actions/workflows/${env.GITHUB_WORKFLOW}/dispatches`;
  const resp = await fetch(url, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${env.GITHUB_PAT}`,
      Accept: "application/vnd.github+json",
      "User-Agent": "vk-to-facebook-watcher",
      "Content-Type": "application/json",
    },
    body: JSON.stringify({ ref: env.GITHUB_REF || "main" }),
  });
  if (!resp.ok) {
    const text = await resp.text();
    throw new Error(`GitHub dispatch failed (${resp.status}): ${text.slice(0, 200)}`);
  }
}

export default {
  async fetch() {
    return new Response("VK-to-Facebook 1-minute watcher is active.\n", {
      status: 200,
      headers: { "content-type": "text/plain; charset=utf-8" },
    });
  },

  async scheduled(event, env, ctx) {
    const routes = JSON.parse(env.VK_ROUTES_JSON || "[]");
    let shouldTrigger = false;

    for (const route of routes) {
      const name = String(route.name || route.vk_owner_id);
      const token = (route.vk_token || env.VK_TOKEN || "").trim();
      if (!token) {
        console.error(`[${name}] missing VK token`);
        continue;
      }
      try {
        const latestId = await fetchLatestId(route, token);
        if (!latestId) continue;

        const kvKey = `latest:${name}`;
        const prevId = await env.VK_FB_STATE.get(kvKey);
        if (prevId !== latestId) {
          await env.VK_FB_STATE.put(kvKey, latestId);
          console.log(`[${name}] New item detected: ${latestId} (was: ${prevId || "none"})`);
          shouldTrigger = true;
        }
      } catch (err) {
        console.error(`[${name}] check error: ${err.message}`);
      }
    }

    if (shouldTrigger) {
      await triggerGithubWorkflow(env);
      console.log("Triggered GitHub Actions workflow_dispatch.");
    } else {
      console.log(`Checked ${routes.length} route(s); no new items.`);
    }
  },
};
