// Run against a local static build. Uses only this project's synthetic snapshots.
const { chromium } = require("playwright");
const assert = require("node:assert/strict");
const path = require("node:path");
const fs = require("node:fs");
const {pathToFileURL} = require("node:url");

async function check(p, dir) {
  const errors = [];
  p.on("pageerror", error => errors.push(error.message));
  const url = dir === "--published" ? "https://yuerancao2001-industrial-downtime-analyst.static.hf.space/" : pathToFileURL(path.resolve(dir,"index.html")).href;
  const response=await p.goto(url,{waitUntil:"domcontentloaded",timeout:45000});
  if (dir==="--published") assert(response.ok());
  await p.locator("#events").waitFor();
  const el = name => p.locator("#"+name);
  const count = value => el("report").locator(".kpis strong").allTextContents().then(s=>assert.deepEqual(s.slice(0,2),value));
  await count(["1,475","32"]);
  if (process.argv[3]) await p.screenshot({path:process.argv[3]});
  await el("line").selectOption("B");
  await el("cause").selectOption("等待物料");
  await count(["130","3"]);
  const [file] = await Promise.all([p.waitForEvent("download"),el("download").click()]);
  const rows = fs.readFileSync(await file.path(),"utf8").trim().split("\n").slice(1);
  assert.deepEqual(rows.map(s=>Number(s.split(",").at(-1).replaceAll('"',""))),[45,25,60]);
  await el("cause").selectOption("电气故障");
  assert.match(await el("report").innerText(),/没有匹配/);
  assert.equal(await el("events").count(),0);
  await el("reset").click();
  for (let i=0;i<7;i++) {
    await el("first").selectOption({index:i});
    for (let j=0;j<7;j++) {
      await el("last").selectOption({index:j});
      if (i>j) {
        assert.match(await el("report").innerText(),/不能早于/);
        continue;
      }
      const total=await p.evaluate(([lo,hi])=>window.REPORT.week.daily.slice(lo,hi+1)
        .reduce((s,r)=>s+r.minutes,0), [i,j]);
      const minutes=await el("events").locator("tbody td:last-child").allTextContents();
      assert.equal(minutes.reduce((s,t)=>s+Number(t),0),total);
      assert.equal(await el("report").locator(".grid article").count(),4);
    }
  }
  await el("replay").click();
  const cases=await p.evaluate(()=>window.REPORT.cases);
  assert.equal(cases.length,16);
  for (const r of cases) {
    await el("pick").selectOption(r.id);
    const answer=await el("answer").innerText();
    assert(answer.includes(r.question));
    if (r.result.message) assert(answer.includes(r.result.message));
    const actual=await el("answer").locator("tbody td").allTextContents();
    assert.deepEqual(actual,(r.result.rows||[]).flat().map(String));
    assert.equal(await el("answer").locator("table").count(),r.result.rows?.length?1:0);
  }
  await p.setViewportSize({width:390,height:844});
  for (const tab of ["replay","overview"]) {
    await el(tab).click();
    if (tab==="overview") await el("reset").click();
    assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
  }
  assert.deepEqual(errors,[]);
  console.log("PASS: all 49 date pairs, 16 replays, empty filter, CSV, mobile width");
}

(async()=>{
  const b=await chromium.launch({headless:true,executablePath:process.env.CHROME_BIN,
    proxy:process.env.REPORT_BROWSER_PROXY?{server:process.env.REPORT_BROWSER_PROXY}:undefined,args:["--disable-gpu","--disable-background-networking"]});
  try {
    await check(await b.newPage({viewport:{width:1230,height:996},timezoneId:"America/New_York"}),process.argv[2]);
  } finally {await b.close();}
})().catch(e=>{console.error(e);process.exitCode=1});
