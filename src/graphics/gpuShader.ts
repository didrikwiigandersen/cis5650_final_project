export async function compileShader(device: GPUDevice, label: string, code: string): Promise<GPUShaderModule> {
  const module = device.createShaderModule({ label, code });
  const info = await module.getCompilationInfo();
  const errors = info.messages.filter(message => message.type === "error");
  if (errors.length) {
    throw new Error(`${label}:\n${errors.map(message => `${message.lineNum}:${message.linePos} ${message.message}`).join("\n")}`);
  }
  return module;
}
