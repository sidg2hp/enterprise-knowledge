"use client";

import Link from "next/link";
import { useState } from "react";
import styles from "./finance.module.css";

const api = (process.env.NEXT_PUBLIC_API_URL || "/api").replace(/\/$/, "");

type Report = {
  accepted: number;
  unscored: number;
  flagged: {
    row: number;
    currency: string;
    amount: string;
    baseline: string;
    threshold: string;
    prior_count: number;
  }[];
  rejected: { row: number; reason: string }[];
};

export default function FinancePage() {
  const [report, setReport] = useState<Report | null>(null);
  const [source, setSource] = useState("");
  const [error, setError] = useState("");
  const [pending, setPending] = useState(false);

  async function analyze(file?: File) {
    setPending(true);
    setError("");
    setReport(null);
    setSource("");
    try {
      if (!file) {
        const sample = await fetch(api + "/finance/sample");
        if (!sample.ok) throw new Error("The sample could not be loaded.");
        file = new File([await sample.blob()], "Synthetic sample.csv", { type: "text/csv" });
      }
      if (file.size > 256 * 1024) throw new Error("Choose a CSV file up to 256 KiB.");
      const body = new FormData();
      body.append("file", file);
      const response = await fetch(api + "/finance/analyze", { method: "POST", body });
      if (!response.ok) {
        const errorBody = await response.json().catch(() => ({}));
        throw new Error(typeof errorBody.detail === "string"
          ? errorBody.detail
          : "The batch could not be analyzed.");
      }
      setReport(await response.json() as Report);
      setSource(file.name);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "The batch could not be analyzed.");
    } finally {
      setPending(false);
    }
  }

  return (
    <main className={styles.workspace}>
      <Link className={styles.back} href="/">← Knowledge workspace</Link>
      <header className={styles.header}>
        <h1>Transaction review</h1>
        <p>Validate a batch and review amounts that exceed their account’s recent spending baseline.</p>
      </header>
      <section className={styles.panel} aria-labelledby="batch-heading">
        <h2 id="batch-heading">Analyze a CSV batch</h2>
        <p>Use synthetic or de-identified data. The report uses CSV line numbers in place of account and transaction IDs.</p>
        <div className={styles.actions}>
          <button type="button" onClick={() => void analyze()} disabled={pending}>Run synthetic sample</button>
          <label className={styles.upload}>
            Upload a CSV
            <input type="file" accept=".csv,text/csv" disabled={pending} onChange={(event) => {
              const file = event.currentTarget.files?.[0];
              event.currentTarget.value = "";
              if (file) void analyze(file);
            }} />
          </label>
          <a href={api + "/finance/sample"} download="sample-transactions.csv">Sample CSV</a>
        </div>
        <details>
          <summary>CSV format and scoring</summary>
          <p>Include transaction_id, account_id, timestamp, amount, and currency. Use ISO 8601 timestamps with an offset, positive amounts, and three-letter uppercase currency codes.</p>
          <p>Scoring starts after five earlier transactions for the same account and currency. The threshold is the greater of three times the median or the median plus six median absolute deviations, using up to 30 earlier transactions.</p>
        </details>
        {pending && <p role="status">Analyzing transactions…</p>}
        {error && <p className={styles.error} role="alert">{error}</p>}
      </section>
      {report && (
        <section className={styles.results} aria-label="Batch report">
          <div role="status">Report ready for <strong>{source}</strong></div>
          <dl className={styles.metrics}>
            <div><dt>Valid transactions</dt><dd>{report.accepted}</dd></div>
            <div><dt>Insufficient history</dt><dd>{report.unscored}</dd></div>
            <div><dt>Flagged for review</dt><dd>{report.flagged.length}</dd></div>
            <div><dt>Rejected records</dt><dd>{report.rejected.length}</dd></div>
          </dl>
          <section className={styles.panel} aria-labelledby="flagged-heading">
            <h2 id="flagged-heading">Flagged transactions</h2>
            {report.flagged.length === 0 ? <p>No scored transactions exceeded their threshold.</p> : (
              <div className={styles.tableScroll}>
                <table>
                  <thead><tr><th>CSV line</th><th>Currency</th><th>Amount</th><th>Median</th><th>Threshold</th><th>Prior transactions</th></tr></thead>
                  <tbody>{report.flagged.map((item) => (
                    <tr key={item.row}>
                      <td>{item.row}</td><td>{item.currency}</td><td>{item.amount}</td>
                      <td>{item.baseline}</td><td>{item.threshold}</td><td>{item.prior_count}</td>
                    </tr>
                  ))}</tbody>
                </table>
              </div>
            )}
          </section>
          <section className={styles.panel} aria-labelledby="rejected-heading">
            <h2 id="rejected-heading">Data quality issues</h2>
            {report.rejected.length === 0 ? <p>All records passed validation.</p> : (
              <ul>{report.rejected.map((item) => <li key={item.row}>Line {item.row} · {item.reason}</li>)}</ul>
            )}
          </section>
        </section>
      )}
    </main>
  );
}
