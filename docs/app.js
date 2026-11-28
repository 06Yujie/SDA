'use strict';
const $=s=>document.querySelector(s), $$=s=>[...document.querySelectorAll(s)];
let examples=[], category='attributes', current=1, mode='side';
const names={objects:'Object',attributes:'Attribute',actions:'Action',quantities:'Quantity',backgrounds:'Background'};
function escapeHTML(s){return s.replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));}
function captionDiff(a,b){const aw=a.split(' '),bw=b.split(' ');let start=0,end=0;while(start<Math.min(aw.length,bw.length)&&aw[start]===bw[start])start++;while(end<Math.min(aw.length,bw.length)-start&&aw[aw.length-1-end]===bw[bw.length-1-end])end++;function fixed(words,color){if(start>=words.length-end)return escapeHTML(words.join(' '));return words.slice(0,start).map(escapeHTML).join(' ')+(start?' ':'')+`<mark class="${color}">`+escapeHTML(words.slice(start,words.length-end).join(' '))+'</mark>'+(end?' '+escapeHTML(words.slice(words.length-end).join(' ')):'');}return [fixed(aw,'blue'),fixed(bw,'')];}
function group(){return examples.filter(e=>e.edit_type===category);}
const imageCache = new Map();
let exampleRequest = 0;
let displayedExample = null;

async function decodeImage(image) {
  if (typeof image.decode === 'function') {
    await image.decode();
  } else if (!image.complete || !image.naturalWidth) {
    await new Promise((resolve, reject) => {
      image.addEventListener('load', resolve, {once: true});
      image.addEventListener('error', reject, {once: true});
    });
  }
  return image;
}

function exampleImageUrl(path) {
  return path.startsWith('data:') ? path : 'assets/'+path;
}

function loadExampleImage(path, priority = 'auto') {
  const url = exampleImageUrl(path);
  const cached = imageCache.get(url);
  if (cached) {
    if (priority !== 'low') cached.image.fetchPriority = priority;
    return cached.ready;
  }
  const image = new Image();
  image.decoding = 'async';
  image.fetchPriority = priority;
  image.src = url;
  const entry = {image};
  entry.ready = decodeImage(image).catch(error => {
    if (imageCache.get(url) === entry) imageCache.delete(url);
    throw error;
  });
  imageCache.set(url, entry);
  return entry.ready;
}

async function prepareExampleImage(path, id, caption) {
  const loaded = await loadExampleImage(path);
  const image = loaded.cloneNode(false);
  image.id = id;
  image.alt = caption;
  await decodeImage(image);
  return image;
}

function preloadAdjacentExamples(list, index) {
  for (const adjacent of new Set([
    (index + 1) % list.length,
    (index + list.length - 1) % list.length,
  ])) {
    for (const path of [list[adjacent].original_image, list[adjacent].edited_image]) {
      loadExampleImage(path, 'low').catch(() => {});
    }
  }
}

async function renderExample() {
  const list = group();
  const selectedIndex = current;
  const selectedCategory = category;
  const example = list[selectedIndex];
  if (!example) return;
  const request = ++exampleRequest;
  const panel = $('#example-panel');
  panel.setAttribute('aria-busy', 'true');
  $('#example-load-status').textContent = 'Loading image pair…';
  try {
    const images = await Promise.all([
      prepareExampleImage(example.original_image, 'example-original', example.original_caption),
      prepareExampleImage(example.edited_image, 'example-edited', example.edited_caption),
      prepareExampleImage(example.original_image, 'wipe-original', example.original_caption),
      prepareExampleImage(example.edited_image, 'wipe-edited', example.edited_caption),
    ]);
    if (request !== exampleRequest) return;
    const [originalCaption, editedCaption] = captionDiff(
      example.original_caption, example.edited_caption);
    for (const image of images) $('#' + image.id).replaceWith(image);
    displayedExample = example;
    $('#original-caption').innerHTML = originalCaption;
    $('#edited-caption').innerHTML = editedCaption;
    $('#wipe-captions').innerHTML = originalCaption +
      ' <span aria-hidden="true"> · </span> ' + editedCaption;
    $('#change-pill').textContent = names[selectedCategory].toUpperCase() + ' CHANGE';
    $('#example-counter').textContent = `${selectedIndex + 1} / ${list.length}`;
    $('#thumbnails').replaceChildren(...list.map((item, index) => {
      const button = document.createElement('button');
      button.setAttribute('aria-label', `Example ${index + 1}: ${item.original_caption}`);
      button.setAttribute('aria-pressed', String(index === selectedIndex));
      const image = document.createElement('img');
      image.src = exampleImageUrl(item.original_image);
      image.alt = '';
      image.loading = 'lazy';
      button.append(image);
      button.addEventListener('click', () => {
        category = selectedCategory;
        current = index;
        renderExample();
      });
      return button;
    }));
    $$('[data-category]').forEach(tab => {
      const selected = tab.dataset.category === selectedCategory;
      tab.setAttribute('aria-selected', String(selected));
      tab.tabIndex = selected ? 0 : -1;
    });
    $('#example-load-status').textContent = '';
    preloadAdjacentExamples(list, selectedIndex);
  } catch (error) {
    if (request === exampleRequest) {
      $('#example-load-status').textContent = 'Pair could not load. Please try again.';
    }
  } finally {
    if (request === exampleRequest) panel.setAttribute('aria-busy', 'false');
  }
}
$$('[data-category]').forEach(t=>t.addEventListener('click',()=>{category=t.dataset.category;current=0;renderExample();}));
$('#previous').addEventListener('click',()=>{current=(current+group().length-1)%group().length;renderExample();});$('#next').addEventListener('click',()=>{current=(current+1)%group().length;renderExample();});$('#shuffle').addEventListener('click',()=>{current=(current+1+Math.floor(Math.random()*(group().length-1)))%group().length;renderExample();});
$$('[data-mode]').forEach(b=>b.addEventListener('click',()=>{mode=b.dataset.mode;$('#comparison').hidden=mode!=='side';$('#wipe-view').hidden=mode!=='wipe';$$('[data-mode]').forEach(x=>x.setAttribute('aria-pressed',String(x===b)));}));$('#wipe-slider').addEventListener('input',e=>$('.wipe-canvas').style.setProperty('--split',e.target.value+'%'));
$$('[data-zoom]').forEach(b=>b.addEventListener('click',()=>{const e=displayedExample;if(!e)return;const original=b.dataset.zoom==='original';$('#lightbox-image').src='assets/'+(original?e.original_image:e.edited_image);$('#lightbox-image').alt=original?e.original_caption:e.edited_caption;$('#lightbox-caption').textContent=original?e.original_caption:e.edited_caption;$('#lightbox').showModal();}));$('#close-lightbox').addEventListener('click',()=>$('#lightbox').close());$('#lightbox').addEventListener('click',e=>{if(e.target===$('#lightbox'))$('#lightbox').close();});
function updateLossIllustration(){const positiveAngle=65-Number($('#alignment').value),negativeAngle=Number($('#separation').value);function draw(selector,angle,length,offset){const radians=(angle-65)*Math.PI/180,x=80+length*Math.cos(radians),y=220+length*Math.sin(radians);$(selector+' path').setAttribute('d',`M80 220 ${x} ${y}`);}draw('#text-vector',positiveAngle,180,-12);draw('#negative-vector',negativeAngle,215,22);const paired=Math.cos(positiveAngle*Math.PI/180),other=Math.cos(negativeAngle*Math.PI/180),gap=paired-other,marginLoss=Math.max(0,0.2-gap);$('#angle-label').textContent=positiveAngle+'° apart';$('#negative-angle-label').textContent=negativeAngle+'° apart';$('#direction-loss').textContent=(1-paired).toFixed(3);$('#margin-loss').textContent=marginLoss.toFixed(3);$('#margin-status').textContent=`Similarity gap: ${gap.toFixed(3)} · ${gap>=0.2?'Margin satisfied':'Margin not yet met'}`;$('#margin-status').classList.toggle('satisfied',gap>=0.2);}$('#alignment').addEventListener('input',updateLossIllustration);$('#separation').addEventListener('input',updateLossIllustration);updateLossIllustration();
const resultData={composition:{title:'Compositional matching · Group score (%)',labels:['VarFamily-40K','Winoground'],so:[[44.74,63.06],[3.75,7.25]]},zero:{title:'Zero-shot classification · Top-1 (%)',labels:['ImageNet-R','CIFAR-100','Oxford Pets','Food-101','Flowers-102'],so:[[46.64,58.73],[36.21,50.33],[75.58,86.89],[61.87,77.39],[66.29,75.41]]},linear:{title:'Linear probing · Top-1 (%)',labels:['CIFAR-100','Oxford Pets','Food-101','Flowers-102'],so:[[43.57,59.90],[62.16,87.47],[67.77,81.75],[66.44,89.09]]},vlm:{title:'Multimodal VLM · Qwen3-1.7B',labels:['GQA · acc','ScienceQA · acc','InfoVQA · ANLS','ChartQA · rAcc','RealWorldQA · acc','AI2D · acc','MMStar · acc','TextCaps · CIDEr','MME · score','OCRBench · score'],so:[[61.95,62.11],[70.46,71.66],[17.25,17.92],[18.96,19.56],[55.69,56.99],[60.59,59.20],[37.87,38.60],[0.67,0.84],[1685.48,1685.70],[353,365]]}};
let result='composition';function renderResults(){const data=resultData[result];const values=data.so;$('#chart-title').textContent=data.title;$('#chart').innerHTML=values.map((v,i)=>{const max=result==='vlm'?Math.max(...v)*1.23:120;return `<div class="chart-row"><span class="chart-label">${data.labels[i]}</span><div class="bar-pair">${v.map((n,j)=>{const w=n/max*100;return `<div class="bar-track" style="--w:${w}%"><div class="bar ${j?'ours':''}" style="width:${w}%"></div><span class="bar-value">${n.toFixed(2)}</span></div>`;}).join('')}</div></div>`;}).join('');const tableRows=values.map((v,i)=>`<tr><td>${data.labels[i]}</td><td>${v[0].toFixed(2)}</td><td>${v[1].toFixed(2)}</td><td>${v[1]>=v[0]?'+':''}${(v[1]-v[0]).toFixed(2)}${result==='vlm'?'':' pp'}</td></tr>`).join('');$('#result-table').innerHTML=tableRows;$('#result-details').hidden=false;$$('[data-result]').forEach(t=>{t.setAttribute('aria-selected',String(t.dataset.result===result));t.tabIndex=t.dataset.result===result?0:-1;});}
$$('[data-result]').forEach(t=>t.addEventListener('click',()=>{result=t.dataset.result;renderResults();}));renderResults();
$$('[role=tablist]').forEach(list=>list.addEventListener('keydown',e=>{const tabs=[...list.querySelectorAll('[role=tab]')];let i=tabs.indexOf(document.activeElement);if(i<0)return;if(e.key==='ArrowRight')i=(i+1)%tabs.length;else if(e.key==='ArrowLeft')i=(i+tabs.length-1)%tabs.length;else if(e.key==='Home')i=0;else if(e.key==='End')i=tabs.length-1;else return;e.preventDefault();tabs[i].click();tabs[i].focus();}));
$('#copy-bib').addEventListener('click',async()=>{try{await navigator.clipboard.writeText($('#bibtex').textContent);$('#copy-status').textContent='Citation copied.';$('#copy-bib').textContent='Copied ✓';}catch{const selection=window.getSelection(),range=document.createRange();range.selectNodeContents($('#bibtex'));selection.removeAllRanges();selection.addRange(range);$('#copy-status').textContent='Citation selected. Press Ctrl+C or ⌘C to copy.';}});
examples=JSON.parse($('#examples-data').textContent);renderExample();
