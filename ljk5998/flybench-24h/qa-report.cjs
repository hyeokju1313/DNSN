const path=require('path'),fs=require('fs');
const {chromium}=require('playwright');
const {pathToFileURL,fileURLToPath}=require('url');
(async()=>{
 const folder=path.resolve(process.argv[2]||'runs/reproduction/report');
 const browser=await chromium.launch({headless:true});
 try{
  const page=await browser.newPage({viewport:{width:1440,height:1000}}),errors=[];
  page.on('pageerror',e=>errors.push(String(e)));await page.goto(pathToFileURL(path.join(folder,'index.html')).href);
  // The report uses native lazy loading. Exercise scrolling before checking
  // off-screen images; load completion alone intentionally does not load them.
  for(const img of await page.locator('img').all())await img.scrollIntoViewIfNeeded();
  await page.waitForFunction(()=>[...document.images].every(i=>i.complete&&i.naturalWidth>0),{timeout:10000});
  await page.evaluate(()=>window.scrollTo(0,0));
  const images=await page.locator('img').evaluateAll(nodes=>nodes.map(i=>({src:i.getAttribute('src'),loaded:i.complete&&i.naturalWidth>0})));
  if(images.length!==7||images.some(i=>!i.loaded))throw Error('Report image missing '+JSON.stringify(images));
  const links=await page.locator('a[href]').evaluateAll(nodes=>nodes.map(a=>a.href));
  for(const link of links){if(link.startsWith('file:')){const url=new URL(link);url.hash='';if(!fs.existsSync(fileURLToPath(url)))throw Error('Broken local link '+link);}}
  await page.screenshot({path:path.join(folder,'qa-desktop.png')});await page.setViewportSize({width:360,height:800});
  const mobile=await page.evaluate(()=>({viewport:innerWidth,body:document.body.scrollWidth}));
  if(mobile.body>mobile.viewport+1)throw Error('Mobile overflow '+JSON.stringify(mobile));
  await page.screenshot({path:path.join(folder,'qa-mobile.png')});if(errors.length)throw Error(errors.join('\n'));
  fs.writeFileSync(path.join(folder,'browser_qa.json'),JSON.stringify({pass:true,images,localLinks:links.length,mobile,errors},null,2));
  console.log('REPORT BROWSER QA PASS',images.length,'figures;',links.length,'links');
 }finally{await browser.close();}
})().catch(error=>{console.error(error);process.exitCode=1;});
