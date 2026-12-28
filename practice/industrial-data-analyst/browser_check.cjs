// Optional browser checks against an already running local Streamlit server.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { chromium } = require("playwright");

async function check(page) {
  const port = Number(process.env.REPORT_PORT || 8501);
  assert(Number.isInteger(port) && port > 0 && port < 65536);
  const exact = text => page.getByText(text, {exact: true}).first();
  const button = name => page.getByRole("button", {name, exact: true});
  const plots = page.locator(".js-plotly-plot");
  const main = page.locator('[data-testid="stMain"]');
  const select = async (index, key) => {
    await page.locator('[data-baseweb="select"]').nth(index).click();
    await page.keyboard.type(key);
    await page.getByRole("option", {name: new RegExp("^" + key)}).click();
  };
  const csv = async () => {
    const [file] = await Promise.all([page.waitForEvent("download"), button("导出 CSV").click()]);
    const data = fs.readFileSync(await file.path(), "utf8");
    assert.equal(data.charCodeAt(0), 0xfeff);
    return data.slice(1).trim().split("\n");
  };
  const preview = async name => {
    if (!process.argv.includes("--save")) return;
    await main.evaluate(el => el.scrollTop = 0);
    await page.evaluate(() => document.fonts.ready);
    await page.waitForTimeout(1150); // allow chart animations to settle before capture
    await page.screenshot({path: path.join(__dirname, "preview", name + ".png")});
  };
  await page.goto("http://127.0.0.1:" + port);
  await plots.nth(3).waitFor();
  await exact("1,475").waitFor();
  await preview("dashboard");
  const events = await csv();
  assert.equal(events.length, 33);
  assert.equal(events.slice(1).reduce((n, row) => n + Number(row.split(",").at(-1)), 0), 1475);
  await select(2, "B");
  await exact("330").waitFor();
  await select(3, "电气故障");
  await exact("没有匹配记录").waitFor();
  await plots.first().waitFor({state:"detached"});
  await button("重置").click();
  await plots.nth(3).waitFor();
  await exact("1,475").waitFor();
  await button("问答回放").click();
  await exact("分组统计").waitFor();
  await page.setViewportSize({width:1340, height:1340});
  await page.getByText("查询前后数据与表结构指纹一致").waitFor();
  await preview("replay");
  assert.deepEqual((await csv()).slice(1), ["点检,3", "等待物料,3", "换型调整,2", "机械故障,2"]);
  for (const [id, label] of [["D14","汇总值"], ["D16","空结果"], ["D17","需要补充条件"],
                            ["R12","缺少数据或能力"], ["W03","拒绝写入"], ["W04","调用未通过检查"]]) {
    await select(0, id);
    await exact(label).waitFor();
    await plots.first().waitFor({state:"detached"});
    const metrics = page.locator('[data-testid="stMetricValue"]');
    if (id === "D14") {
      await metrics.nth(1).waitFor();
      assert.deepEqual((await metrics.allTextContents()).map(s => s.trim()), ["0", "0"]);
    } else {
      await button("导出 CSV").waitFor({state:"detached"});
      assert.equal(await metrics.count(), 0);
    }
  }
  await page.setViewportSize({width:390, height:844});
  await button("运行看板").click();
  await plots.nth(3).waitFor();
  await plots.nth(3).scrollIntoViewIfNeeded();
  assert(await main.evaluate(el => el.scrollWidth === el.clientWidth));
  assert.equal(await page.locator('[data-testid="stException"]').count(), 0);
  console.log("OK: overview, filters, reset, CSV x2, seven replay states, 390px viewport.");
}

(async () => {
  const browser = await chromium.launch({headless:true, args:["--disable-gpu"], executablePath:process.env.CHROME_BIN});
  try {
    const page = await browser.newPage({viewport:{width:1340,height:984}, locale:"zh-CN"});
    const errors = [];
    page.on("pageerror", error => errors.push(error.message));
    await check(page);
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
