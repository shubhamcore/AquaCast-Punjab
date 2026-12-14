const {chromium}=require('playwright');
const fs=require('node:fs/promises');
const assert=require('node:assert/strict');
(async()=>{
 const browser=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',args:['--disable-background-networking','--disable-gpu']});
 const page=await browser.newPage({acceptDownloads:true});
 const origin=process.env.AQUACAST_URL || 'https://aquacast-rise-full.streamlit.app/';
 if(process.env.AQUACAST_OFFLINE==='1')await page.context().route('**/*',route=>{const u=new URL(route.request().url());return ['localhost','127.0.0.1'].includes(u.hostname)||['data:','blob:','about:'].includes(u.protocol)?route.continue():route.abort()});
 try{
  await page.goto(origin,{waitUntil:'domcontentloaded',timeout:90000});
  let app;
  for(let i=0;i<100&&!app;i++){
   for(const frame of page.frames())if(await frame.getByTestId('stSidebar').getByText('Finals release · Drought caps and measured station checks').count() && await frame.getByTestId('stFileUploader').filter({hasText:'Optional local market history'}).count())app=frame;
   if(!app && !process.env.AQUACAST_OFFLINE && i>0 && i%15===0 && !await page.getByTestId("stSidebar").count())await page.reload({waitUntil:'domcontentloaded'});
   if(!app){for(const frame of page.frames()){const wake=frame.getByText(/Yes, get this app back up/i).first();if(await wake.isVisible().catch(()=>false)){await wake.click({timeout:6000}).catch(()=>{});console.log("Requested free-tier wake");break}}if(i%6===0)console.log('Startup:',(await page.locator('body').innerText()).slice(-420));await page.waitForTimeout(4000)}
  }
  assert.ok(app,'Anonymous session could not see the application.');
  const sidebar=app.getByTestId('stSidebar');
  await sidebar.getByText('AquaCast 3.2 · Punjab farm decision support').waitFor({timeout:90000});
  console.log('Anonymous AquaCast 3.2 session',origin);
  await app.getByRole('button',{name:'Load demo for this farm'}).click();
  await app.getByRole('button',{name:'Apply Recommended Plan'}).click({timeout:180000});
  await app.getByText(/Active plan .*Balanced Sustainability/).first().waitFor({timeout:90000});
  const cashDownload=page.waitForEvent('download',{timeout:45000});
  await app.getByText('Cash flow CSV',{exact:true}).first().click();
  const cash=await cashDownload;
  const cashBody=await fs.readFile(await cash.path(),'utf8');
  const facts=JSON.parse(await fs.readFile(require('path').join(__dirname,'../reports/deck_facts.json'),'utf8'));
  console.log("Public exported ID",cashBody.split(/\r?\n/)[1].split(',')[0],"expected",facts.scenario_id,"has year-one comparison",await app.getByText(/Keeping the current rotation gives/).count());
  assert.ok(cashBody.includes('first_year_cash') && cashBody.includes(facts.scenario_id)); console.log('Applied case and downloaded case finance CSV',facts.scenario_id);
  const ledgerDownload=page.waitForEvent('download');await app.getByText('Monthly stress ledger CSV',{exact:true}).click();
  const ledger=await fs.readFile(await (await ledgerDownload).path(),'utf8');assert.ok(ledger.includes('Severe')&&ledger.includes(facts.scenario_id)&&ledger.trim().split(/\r?\n/).length===181);
  console.log('Monthly export: 180 rows, three scenarios, applied ID matched.');
  const caseDownload=page.waitForEvent('download');await app.getByText('Case study · print or save (Hindi / Punjabi supported)',{exact:true}).click();
  const caseText=await fs.readFile(await (await caseDownload).path(),'utf8');assert.ok(caseText.includes(facts.scenario_id)&&caseText.includes('Awaiting dated follow-up'));
  console.log('Standalone field case downloaded with applied ID and missing-feedback label.');
  const jsonDownload=page.waitForEvent('download');await app.getByText('Scenario JSON',{exact:true}).click();
  const jsonFile=await jsonDownload;
  const exported=JSON.parse(await fs.readFile(await jsonFile.path(),'utf8'));
  assert.ok(exported.finance.water_feasible);
  assert.ok(Object.values(exported.finance.monthly_cases).every(c=>c.pumping_m3<=c.pumping_cap_m3 && c.water_feasible));
  assert.ok(exported.paired_sensitivity.find(c=>c.case==='Receipts one month later').difference_INR<0);
  assert.equal(exported.id,facts.scenario_id);assert.equal(exported.version,'3.2.0');assert.ok(Math.abs(exported.finance.first_year_cash-facts.finance.first_year_cash)<.01);
  console.log('Downloaded scenario JSON with matching cash and ID.');
  const pdfDownload=page.waitForEvent('download',{timeout:45000});
  await app.getByText('Download Complete Farm Action Plan',{exact:true}).first().click();
  const farmPdf=await pdfDownload;console.log('PDF transfer',farmPdf.suggestedFilename(),await farmPdf.failure());
  assert.equal((await fs.readFile(await farmPdf.path())).subarray(0,5).toString(),'%PDF-');
  console.log('Downloaded real PDF',farmPdf.suggestedFilename());
  assert.equal(await sidebar.getByText('Presentation',{exact:true}).count(),0);
  for(const [name,last] of [['Farmer','AI Advisor'],['Farmer Phone','Farmer name'],['Climate Operations','Verification'],['Forecast Lab','Model Lab']]){
   if(name!=="Farmer")await sidebar.getByText(name,{exact:true}).first().click({timeout:90000});
   await app.getByText(last,{exact:false}).first().waitFor({state:'attached',timeout:180000});
   if(name==='Farmer')await app.getByText('Language layer',{exact:true}).first().waitFor({state:'attached',timeout:180000});
   if(name==='Climate Operations')await app.getByText('What would make this verifiable',{exact:true}).first().waitFor({state:'attached',timeout:300000});
   if(name==='Forecast Lab')await app.getByText('AquaCast-Punjab · physics-informed hybrid',{exact:false}).first().waitFor({state:'attached',timeout:420000});
   await app.waitForFunction(()=>!document.querySelector('[data-testid="stStatusWidgetRunningIcon"]'),null,{timeout:180000});
   const tabs=app.getByRole('tablist').first().getByRole('tab');const labels=await tabs.allTextContents();let chartCount=0;console.log(name,labels);
   for(let i=0;i<labels.length;i++){
    const t=tabs.nth(i);if(!await t.isVisible())continue;await t.click();
    const id=await t.getAttribute('aria-controls');
    const panel=id?app.locator('[id="'+id+'"]'):app.getByRole('tabpanel').filter({visible:true}).first();
    await panel.waitFor({state:'visible'});
    await app.waitForFunction(panelId=>{const el=document.getElementById(panelId);return el && (el.innerText.trim().length>10 || el.querySelector('[data-testid="stPlotlyChart"]'));},id,{timeout:60000});
    for(let pending=0;pending<50;pending++){
      const skeleton=panel.getByTestId('stSkeleton').first();
      if(!await skeleton.count())break;
      await skeleton.scrollIntoViewIfNeeded({timeout:5000}).catch(()=>{});
      await page.waitForTimeout(300);
    }
    const boxes=panel.locator('[data-testid="stPlotlyChart"], [data-testid="stPlotlyChartPendingState"]');
    const expected=({'Farmer':[3,2,1,2,1,0,1,0],'Climate Operations':[1,2,1,2,0,1,0],'Forecast Lab':[1,4,3,5,0]}[name]||[])[i]||0;
    if(expected)await boxes.nth(expected-1).waitFor({state:'attached',timeout:120000});
    if(!await boxes.count())console.log('Panel',labels[i],(await panel.innerText()).slice(0,55),await panel.locator('[data-testid*="lotly"]').count());
    for(let j=0;j<await boxes.count();j++){
     const box=boxes.nth(j);if(!await box.isVisible())continue;await box.scrollIntoViewIfNeeded();const el=box.locator('.js-plotly-plot');
     await el.waitFor({state:'visible',timeout:45000});assert.ok(await el.evaluate(n=>n.data?.length>0 && !!n._fullLayout),'Missing chart traces');
     chartCount++;
    }
    if(name==='Forecast Lab' && i===4){
     const sub=panel.getByRole('tablist').first().getByRole('tab');await sub.first().waitFor({timeout:180000});
     for(let k=0;k<await sub.count();k++){
      await sub.nth(k).click();const child=app.locator('[id="'+await sub.nth(k).getAttribute('aria-controls')+'"]');await child.waitFor({state:'visible'});
      const graphs=child.getByTestId('stPlotlyChart');for(let g=0;g<await graphs.count();g++){const chart=graphs.nth(g);if(!await chart.isVisible())continue;await chart.scrollIntoViewIfNeeded();const trace=chart.locator('.js-plotly-plot');await trace.waitFor({state:'visible'});assert.ok(await trace.evaluate(n=>n.data?.length>0 && !!n._fullLayout));}console.log('Checked lender subtab',await sub.nth(k).innerText());
     }
    }
   }
   if(name==='Farmer Phone'){await app.getByText('Home',{exact:true}).last().click();await app.getByText('WhatsApp',{exact:true}).first().click();}
   else assert.ok(chartCount>0,'No graphs on '+name);
   if(name==='Forecast Lab'){
    await app.getByText('Measured monitoring station · date, native level and outlook',{exact:true}).click();
    assert.ok(await app.getByText(/on the station's recorded scale/).first().isVisible());
    console.log('Verified dated station reading beside the historical district forecast.');
    await app.getByRole('tab',{name:/Digital Twin/}).first().click();
    for(const [label,suffix] of [['Full daily timeseries (CSV)','daily_timeseries.csv'],['Well-network risk table (CSV)','well_risk.csv']]){
     const pending=page.waitForEvent('download',{timeout:45000});
     await app.getByText(label,{exact:false}).first().click();const file=await pending;
     assert.ok(file.suggestedFilename().endsWith(suffix));const data=await fs.readFile(await file.path(),'utf8');
     const lines=data.trim().split(/\r?\n/);assert.ok(lines.length>2);assert.ok(lines[0].includes(','));
     if(suffix.startsWith('daily'))assert.ok(lines[0].includes('gw_level_mbgl'));
     console.log('CSV',file.suggestedFilename(),lines.length-1,lines[0]);
    }
   }
   if(name==='Farmer Phone'){
    await page.setViewportSize({width:390,height:844});
    await page.waitForTimeout(700);
    const phone=app.locator('.dev').first();
    assert.ok(await phone.isVisible(),'Phone preview visible on mobile');
    assert.equal(await phone.locator('.wtop .who').innerText(),'AquaCast Kisan');
    assert.ok((await phone.locator('.msg.in').first().innerText()).includes(facts.scenario_id));
    assert.equal(await phone.locator('pre,code').count(),0);
    await phone.screenshot({path:require('path').join(__dirname,'../reports/farmer-phone.png')});
    await page.setViewportSize({width:1280,height:800});
   }
   assert.deepEqual(await app.getByTestId('stException').allTextContents(),[]);console.log('PASS',name,labels,chartCount,'rendered graphs');
  }
  await sidebar.getByText('Farmer',{exact:true}).first().click();
  const priceUpload=app.getByTestId('stFileUploader').filter({hasText:'Optional local market history'}).locator('input[type=file]');
  await priceUpload.waitFor({state:'attached',timeout:90000});
  await priceUpload.setInputFiles({name:'test-local-market.csv',mimeType:'text/csv',
   buffer:Buffer.from('crop,market,date,min_inr_q,modal_inr_q,max_inr_q\ncotton,QA illustrative market,2025-01-02,3000,3500,4000')});
  await app.getByText(/QA illustrative market; user-supplied modal quotes/).first().waitFor({state:'attached',timeout:60000});
  assert.deepEqual(await app.getByTestId('stException').allTextContents(),[]);
  console.log('Uploaded and parsed an illustrative dated cotton quote in a fresh anonymous session.');
  if(process.env.AQUACAST_OFFLINE==='1'||process.env.AQUACAST_VERIFY_CASE==='1'){
    const fixture={...exported,baseline:{...exported.baseline,field_record:{case_id:'QA synthetic',cycle_start:'2026-06-01',intended:'Compare two options',feedback:'QA test only'}}};
    const upload=app.getByTestId('stFileUploader').filter({hasText:'Reopen a saved AquaCast scenario'}).locator('input[type=file]');
    await upload.setInputFiles({name:'qa-field.json',mimeType:'application/json',buffer:Buffer.from(JSON.stringify(fixture))});
    await app.getByRole('button',{name:'Recalculate saved inputs'}).click();
    const caseReady=app.getByText(/Export case QA synthetic · [a-f0-9]{12}/).first();try{await caseReady.waitFor({timeout:120000})}catch(error){console.log('Case reopen diagnostics',await app.getByTestId('stAlert').allTextContents(),await app.getByText(/Export case .*engine/).allTextContents(),await app.getByTestId('stException').allTextContents());throw error}
    const caseID=(await caseReady.innerText()).match(/· ([a-f0-9]{12}) ·/)[1];assert.notEqual(caseID,exported.id);
    await app.getByRole('button',{name:'Apply Recommended Plan'}).click();
    await app.getByText('Active plan '+caseID+' · Balanced Sustainability',{exact:true}).waitFor({timeout:180000});
    const ev=page.waitForEvent('download');await app.getByText('Scenario JSON',{exact:true}).click();
    const observed=JSON.parse(await fs.readFile(await (await ev).path(),'utf8'));assert.equal(observed.baseline.field_record.case_id,'QA synthetic');assert.equal(observed.id,caseID);
    console.log('Reopened synthetic field profile through the UI, recalculated and exported its distinct ID.');
  }
  if(process.env.AQUACAST_OFFLINE==='1'){
    const started=Date.now();
    await Promise.all([1,2].map(async()=>{const ctx=await browser.newContext();try{await ctx.route('**/*',r=>new URL(r.request().url()).hostname==='127.0.0.1'?r.continue():r.abort());const isolated=await ctx.newPage();await isolated.goto(origin);await isolated.getByRole('button',{name:'Load demo for this farm'}).waitFor({timeout:150000});assert.equal(await isolated.getByText(/Active plan [a-z0-9]{12}/).count(),0);}finally{await ctx.close()}}));
    console.log('Two simultaneous independent local browser sessions opened in',((Date.now()-started)/1000).toFixed(1),'s; neither inherited the applied case.');
  }
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
