import { istClock, istStamp } from "../lib/format";

export function Masthead({ now }: { now: Date }) {
  return (
    <header className="masthead">
      <div className="brandline">
        <span>
          IPO RADAR<sup>®</sup>
        </span>
        <span>
          {istStamp(now)} · {istClock(now)}
        </span>
      </div>

      <div className="title-row">
        <h1>
          ISSUE MONITOR<span className="dot">.</span>
        </h1>
        <p className="title-note">
          Live subscription
          <br />
          Grey-market premium
          <br />
          Listing-gain model
        </p>
      </div>

      <div className="deck">
        <p>
          Live Indian IPO subscription, grey-market premium and a listing-gain model. Mainboard and SME, one
          screen.
        </p>
        <p className="deck-right">
          India / IN_MAIN + IN_SME
          <br />
          Data: NSE · Chittorgarh · GMP
        </p>
      </div>
    </header>
  );
}
