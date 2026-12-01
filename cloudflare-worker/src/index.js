const VK_API_VERSION = "5.199";

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function vkGet(method, params, vkToken) {
  const url = new URL(`https://api.vk.com/method/${method}`);
  for (const [k, v] of Object.entries(params)) {
    if (v !== undefined && v !== null) {
      url.searchParams.set(k, String(v));
    }
  }
  url.searchParams.set("access_token", vkToken);
  url.searchParams.set("v", VK_API_VERSION);

  let lastErr;
  for (let attempt = 0; attempt < 3; attempt++) {
    try {
      const resp = await fetch(url.toString(), { method: "GET" });
      if (!resp.ok) {
        throw new Error(`VK HTTP ${resp.status}`);
      }
      const data = await resp.json();
      if (data.error) {
        throw new Error(`VK API ${method} error ${data.error.error_code}: ${data.error.error_msg}`);
      }
      return data.response || {};
    } catch (err) {
      lastErr = err;
      if (attempt < 2) {
        await sleep(800 * (attempt + 1));
      }
    }
  }
  throw lastErr;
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
          numId: Number(v.id || 0),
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
        numId: Number(post.id || 0),
        date: Number(post.date || 0),
      });
    }
  }

  try {
    const vids = await vkGet("video.get", { owner_id: oid, count: 5 }, vkToken);
    for (const v of vids.items || []) {
      candidates.push({
        id: `${v.owner_id}_${v.id}`,
        numId: Number(v.id || 0),
        date: Number(v.date || 0),
      });
    }
  } catch (err) {
    console.warn(`[${route.name}] video.get skipped: ${err.message}`);
  }

  if (candidates.length === 0) {
    return null;
  }
  candidates.sort((a, b) => (a.date - b.date) || (a.numId - b.numId));
  return candidates[candidates.length - 1].id;
}

async function triggerGithubWorkflow(env) {
  const url = `https://api.github.com/repos/${env.GITHUB_OWNER}/${env.GITHUB_REPO}/actions/workflows/${env.GITHUB_WORKFLOW}/dispatches`;
  let lastErr;
  for (let attempt = 0; attempt < 3; attempt++) {
    try {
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
      if (resp.ok) {
        return;
      }
      const text = await resp.text();
      throw new Error(`GitHub dispatch failed (${resp.status}): ${text.slice(0, 200)}`);
    } catch (err) {
      lastErr = err;
      if (attempt < 2) {
        await sleep(1000 * (attempt + 1));
      }
    }
  }
  throw lastErr;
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
    const pendingUpdates = [];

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
          pendingUpdates.push({ name, kvKey, latestId, prevId });
        }
      } catch (err) {
        console.error(`[${name}] check error: ${err.message}`);
      }
    }

    if (pendingUpdates.length > 0) {
      // Dispatch GitHub Actions BEFORE advancing KV so transient dispatch failures retry next minute.
      await triggerGithubWorkflow(env);
      for (const u of pendingUpdates) {
        await env.VK_FB_STATE.put(u.kvKey, u.latestId);
        console.log(`[${u.name}] New item detected: ${u.latestId} (was: ${u.prevId || "none"})`);
      }
      console.log("Triggered GitHub Actions workflow_dispatch.");
    } else {
      console.log(`Checked ${routes.length} route(s); no new items.`);
    }
  },
};
