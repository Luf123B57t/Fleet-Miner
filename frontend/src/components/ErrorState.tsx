export function ErrorState({ message }: { message: string }) { return <div className="state-card error-state" role="alert"><strong>Action needed</strong><span>{message}</span></div>; }
