import schema from './node_modules/onnxruntime-web/lib/onnxjs/ort-schema/protobuf/onnx.js';
import {sha256} from '@noble/hashes/sha2';
import {bytesToHex} from '@noble/hashes/utils';

// Only this export has the expected decoder, weight names and stem order.
const digest = '98228931494151762a1c4ab1ec7899a894b1f81fd4a509921a9d2f9bacc50845';

export function vocalGraph(bytes) {
  if (bytesToHex(sha256(bytes)) !== digest) throw new Error('Unsupported SCNet model');
  const {ModelProto} = schema.onnx;
  const model = ModelProto.decode(bytes);
  const graph = model.graph;
  const nodes = [];
  const tiles = new Map();
  for (const node of graph.node) {
    if (node.opType === 'Tile') {
      tiles.set(node.output[0], node.input[0]);
      continue;
    }
    if (node.opType === 'Conv') {
      const tile = tiles.get(node.input[0]);
      if (tile) {
        // Conv([x,x], [A,B]) = Conv(x, A+B). Both kernel halves
        // are constant, so ORT can combine them once at session creation.
        const weight = node.input[1];
        const halves = [weight + '_left', weight + '_right'];
        const sum = weight + '_sum';
        nodes.push({opType:'Split', input:[weight], output:halves,
                    attribute:[{name:'axis', type:2, i:1}]},
                   {opType:'Add', input:halves, output:[sum]});
        node.input[0] = tile;
        node.input[1] = sum;
      }
    }
    nodes.push(node);
  }
  graph.node = nodes;
  const used = new Set(nodes.flatMap(node => node.input));
  graph.initializer = graph.initializer.filter(tensor => used.has(tensor.name));
  // Last three frequency bands. Keep the final four of 16 output
  // channels (left/right, real/imaginary) in each kernel, scale and bias.
  const tensors = new Set(['_am','_an','_ao','_ap','_aq','_2z','_30','_31']);
  for (const tensor of graph.initializer) {
    if (!tensors.has(tensor.name)) continue;
    const axis = tensor.dims.length === 1 ? 0 : 1;
    const rows = axis ? Number(tensor.dims[0]) : 1;
    const size = tensor.rawData.length / rows;
    const width = size / 4;
    const data = new Uint8Array(rows * width);
    for (let i = 0; i < rows; i++) {
      const end = (i + 1) * size;
      data.set(tensor.rawData.subarray(end - width, end), i * width);
    }
    tensor.rawData = data;
    tensor.dims[axis] = 4;
  }
  graph.output[0].type.tensorType.shape.dim[1].dimValue = 4;
  graph.valueInfo = [];
  return ModelProto.encode(model).finish();
}
