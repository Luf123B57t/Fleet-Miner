export function normalizeUserPathInput(value: string): string {
  const normalized = value.trim();
  if (normalized.startsWith('"') && normalized.endsWith('"')) {
    const unquoted = normalized.slice(1, -1).trim();
    if (!unquoted) throw new Error("Đường dẫn không được để trống.");
    if (unquoted.includes('"')) throw new Error("Đường dẫn có dấu ngoặc kép không khớp.");
    return unquoted;
  }
  if (normalized.includes('"')) throw new Error("Đường dẫn có dấu ngoặc kép không khớp.");
  if (!normalized) throw new Error("Đường dẫn không được để trống.");
  return normalized;
}
