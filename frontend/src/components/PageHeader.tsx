export function PageHeader({ eyebrow: _eyebrow, title, description }: { eyebrow: string; title: string; description: string }) {
  return <header className="page-header"><h1>{title}</h1><p>{description}</p></header>;
}
