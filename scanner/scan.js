import * as humanLib from '@vladmandic/human';
import * as tf from '@tensorflow/tfjs-node';
const Human = humanLib.Human || humanLib.default?.Human || humanLib.default;
import sharp from 'sharp';

const URL = process.env.SCRIPT_URL;
const KEY = process.env.SCANNER_KEY;
const BATCH = 100;

const human = new Human({
  backend: 'tensorflow',
  modelBasePath: 'https://vladmandic.github.io/human-models/models/',
  face: { enabled: true, detector: { rotation: false, maxDetected: 30 }, mesh: { enabled: false }, iris: { enabled: false }, description: { enabled: true }, emotion: { enabled: false }, antispoof: { enabled: false }, liveness: { enabled: false } },
  body: { enabled: false }, hand: { enabled: false }, object: { enabled: false }, gesture: { enabled: false },
});

async function get(params) {
  const r = await fetch(URL + '?' + new URLSearchParams({ ...params, key: KEY }));
  return r.json();
}

async function main() {
  await human.load();
  const list = await get({ action: 'scanList' });
  if (!list.ok) throw new Error('Scanner key rejected or folder not found');
  const photos = list.photos;
  const total = photos.length;

  let index = await (await fetch(URL + '?action=getIndex')).json();
  let faces = index.faces || [];
  const doneIds = new Set(faces.map(f => f.photo));
  const doneAlready = new Set(index.scanned || []);
  photos.forEach(p => { if (doneAlready.has(p.id)) doneIds.add(p.id); });

  const todo = photos.filter(p => !doneIds.has(p.id)).slice(0, BATCH);
  console.log('Total photos: ' + total + ', still to scan in this run: ' + todo.length);

  const scanned = new Set(index.scanned || []);
  for (const p of todo) {
    try {
      const res = await get({ action: 'scanPhoto', id: p.id });
      if (!res.ok) { console.log('skip ' + p.name); scanned.add(p.id); continue; }
      const buf = Buffer.from(res.data, 'base64');
      const resized = await sharp(buf).rotate().resize({ width: 1600, withoutEnlargement: true }).jpeg({ quality: 85 }).toBuffer();
      const tensor = human.tf.node.decodeImage(resized, 3);
      const result = await human.detect(tensor);
      human.tf.dispose(tensor);
      for (const face of result.face) {
        if (face.embedding && face.score > 0.5) {
          faces.push({ photo: p.id, name: p.name, vec: face.embedding.map(v => Math.round(v * 10000) / 10000) });
        }
      }
      scanned.add(p.id);
      console.log('scanned ' + p.name + ' faces: ' + result.face.length);
    } catch (e) {
      console.log('error on ' + p.name + ': ' + e.message);
      scanned.add(p.id);
    }
  }

  const body = { key: KEY, faces, scanned: Array.from(scanned), done: scanned.size, total };
  const r = await fetch(URL, { method: 'POST', headers: { 'Content-Type': 'text/plain' }, body: JSON.stringify(body) });
  console.log('saved index: ' + (await r.text()));
}

main().catch(e => { console.error(e); process.exit(1); });
