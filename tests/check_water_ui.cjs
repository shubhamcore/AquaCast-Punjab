const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const fs=require('node:fs/promises');
(async()=>{
 const browser=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe'});
 try {
  const p=await browser.newPage({acceptDownloads:true});
  const url=process.env.AQUACAST_URL||'https://aquacast-rise-full.streamlit.app/';
  await p.goto(url,{waitUntil:'domcontentloaded'});
  let app;
  for(let i=0;i<90&&!app;i++){
   for(const f of p.frames())if(await f.getByText('AquaCast 3.2 · Punjab farm decision support',{exact:true}).count())app=f;
   if(!app)await p.waitForTimeout(1500);
  }
  assert.ok(app,'3.2 UI unavailable');
  await app.getByRole('button',{name:'Load demo for this farm'}).click();
  const chooser=app.getByTestId('stSelectbox').filter({hasText:'Compare an alternative'}).getByRole('combobox');
  await chooser.click({timeout:150000});
  await app.getByRole('option',{name:'Retain current rotation',exact:true}).click();
  await app.getByText(/Annual pumping cap exceeded in Moderate, Severe/).waitFor({timeout:90000});
  const apply=app.getByRole('button',{name:'Apply Recommended Plan'});
  assert.ok(await apply.isDisabled());
  const next=p.waitForEvent('download');
  await app.getByText('Scenario JSON',{exact:true}).click();
  const data=JSON.parse(await fs.readFile(await (await next).path(),'utf8'));
  assert.equal(data.priority,'Retain current rotation');
  assert.equal(data.finance.feasible,false);
  const actual=Object.entries(data.finance.monthly_cases).map(([name,v])=>[name,Math.round(v.pumping_m3),Math.round(v.excess_m3),v.water_feasible]);
  assert.deepEqual(actual,[['Normal',18000,0,true],['Moderate',18529,529,false],['Severe',20116,2116,false]]);
  console.log('PASS',url,'Fresh anonymous browser. Retain reference JSON and blocked Apply agree:',JSON.stringify(actual));
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});

