import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';

const html=fs.readFileSync(process.argv[2],'utf8');
const script=html.split('<script>')[1].split('</script>')[0];
const store=new Map();
function run(code){
 const ids=new Map();let exported='';
 class Element{
  constructor(tag){this.tagName=tag.toUpperCase();this.children=[];this.value='';this.checked=false;this.className='';this.textContent='';this.classList={add:v=>{this.className=v;},remove:()=>{this.className='';}};}
  append(...values){this.children.push(...values);}
  replaceChildren(...values){this.children=[...values];}
  setAttribute(){}
  click(){if(this.tagName==='A')exported=blobs.get(this.href);}
 }
 const blobs=new Map();let sequence=0;
 const document={getElementById:id=>{if(!ids.has(id))ids.set(id,new Element('div'));return ids.get(id);},createElement:tag=>new Element(tag)};
 document.getElementById('band').value='all';
 document.getElementById('role').value='all';
 const sandbox={document,localStorage:{getItem:k=>store.get(k)||null,setItem:(k,v)=>store.set(k,v)},
 Blob:class{constructor(parts){this.text=parts.join('');}},
 URL:{createObjectURL:b=>{const key='blob:'+sequence++;blobs.set(key,b.text);return key;},revokeObjectURL:()=>{}},
 setTimeout:fn=>fn()};
 vm.runInNewContext(code,sandbox);
 return {ids,export:()=>{ids.get('export').onclick();return exported;}};
}
let session=run(script);
assert.match(session.ids.get('status').textContent,/확정 0/);
assert.match(session.export(),/"","false"/);
assert.ok(!session.export().includes('observed_stage'));
const card=session.ids.get('cards').children[0];
const form=card.children.find(e=>e.className==='form');
const select=form.children[0],confirm=form.children[1],note=card.children.find(e=>e.tagName==='TEXTAREA');
select.value='partial_fragment';select.onchange();
assert.match(session.export(),/"partial_fragment","false"/);
confirm.onclick();assert.match(session.export(),/"partial_fragment","true"/);
note.value='=2+3';note.oninput();
assert.match(session.export(),/"partial_fragment","false"/);
confirm.onclick();assert.ok(session.export().includes('"\'=2+3"'));
session=run(script);assert.match(session.ids.get('status').textContent,/확정 1/);
session=run(script.replaceAll('batch_one','batch_two'));assert.match(session.ids.get('status').textContent,/확정 0/);
console.log('Quality confirmation, edit reset, batch isolation, reload, and CSV safety passed.');
