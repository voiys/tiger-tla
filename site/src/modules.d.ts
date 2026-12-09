declare module "*.wasm" {
  const mod: WebAssembly.Module;
  export default mod;
}
declare module "*.wasm?module" {
  const mod: WebAssembly.Module;
  export default mod;
}
declare module "*.bin" {
  const data: ArrayBuffer;
  export default data;
}
declare module "*.txt" {
  const text: string;
  export default text;
}
declare module "*.jpg" {
  const src: string;
  export default src;
}
