"""Week 1 - freeze public on-demand Linux prices for the catalogue (Azure Retail Prices API, no account needed).

    python scripts/03_price_snapshot.py            # region from configs/catalogue.yaml
    python scripts/03_price_snapshot.py --region westeurope

Writes configs/prices_snapshot.csv (sku, vcpu, mem_gb, price_per_hour, currency, region, retrieved_utc,
product_name, sku_name, meter_name). Run once; the file is then frozen (do not re-run after registration).
"""
import argparse
import time

import _bootstrap  # noqa: F401
import pandas as pd
import requests

from drb.config import CONFIGS, RunManifest, load_yaml

API = "https://prices.azure.com/api/retail/prices"


def query(sku: str, region: str) -> list[dict]:
    flt = (f"serviceName eq 'Virtual Machines' and armRegionName eq '{region}' and armSkuName eq '{sku}' "
           f"and priceType eq 'Consumption'")
    url, params, items = API, {"$filter": flt, "currencyCode": "USD"}, []
    while url:
        r = requests.get(url, params=params, timeout=60)
        r.raise_for_status()
        js = r.json()
        items += js.get("Items", [])
        url, params = js.get("NextPageLink"), None
    return items


def pick_linux_on_demand(items: list[dict]) -> dict | None:
    ok = [i for i in items
          if i.get("unitOfMeasure") == "1 Hour"
          and "windows" not in i.get("productName", "").lower()
          and "spot" not in i.get("skuName", "").lower()
          and "low priority" not in i.get("skuName", "").lower()
          and float(i.get("retailPrice", 0)) > 0]
    if not ok:
        return None
    return sorted(ok, key=lambda i: float(i["retailPrice"]))[0]


def main():
    cat = load_yaml("catalogue.yaml")
    ap = argparse.ArgumentParser()
    ap.add_argument("--region", default=cat["region"])
    ap.add_argument("--out", default=str(CONFIGS / "prices_snapshot.csv"))
    args = ap.parse_args()
    man = RunManifest("03_price_snapshot", vars(args))
    rows = []
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    for s in cat["sizes"]:
        it = pick_linux_on_demand(query(s["sku"], args.region))
        if it is None:
            raise SystemExit(f"no Linux on-demand price found for {s['sku']} in {args.region}")
        rows.append({"sku": s["sku"], "vcpu": s["vcpu"], "mem_gb": s["mem_gb"], "price_per_hour": float(it["retailPrice"]),
                     "currency": it.get("currencyCode"), "region": args.region, "retrieved_utc": now,
                     "product_name": it.get("productName"), "sku_name": it.get("skuName"), "meter_name": it.get("meterName")})
        print(f"{s['sku']:<18} {float(it['retailPrice']):8.4f} USD/h  ({it.get('productName')} / {it.get('skuName')})")
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    man.output("prices", args.out)
    man.note(f"Azure Retail Prices API, region {args.region}, retrieved {now}")
    print(f"written {args.out}\nmanifest: {man.save()}")


if __name__ == "__main__":
    main()
