export interface RequestTicket { generation: number; key: string; }

export class RequestGate {
  private generation = 0;

  invalidate(): void { this.generation += 1; }

  begin(key: string): RequestTicket {
    this.generation += 1;
    return { generation: this.generation, key };
  }

  accepts(ticket: RequestTicket): boolean { return ticket.generation === this.generation; }
}
