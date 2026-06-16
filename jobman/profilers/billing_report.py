# pip install google-cloud-bigquery pandas
from __future__ import annotations
from typing import List, Tuple, Optional
from dataclasses import dataclass

# -------------------------
# 1) 可编辑的 Category 规则
# -------------------------
@dataclass
class CategoryRule:
    name: str
    service_contains: List[str] = None   # 在 service.description 中匹配的关键词（任一命中）
    sku_contains: List[str] = None       # 在 sku.description 中匹配的关键词（任一命中）

# 你可以按需增删规则；匹配按顺序第一个命中的规则为准
DEFAULT_CATEGORY_RULES: List[CategoryRule] = [
    # Storage
    CategoryRule(name="storage", service_contains=["Cloud Storage"]),
    CategoryRule(name="storage", sku_contains=["Persistent Disk", "PD Capacity", "Filestore", "Snapshot"]),
    # Network / Egress
    CategoryRule(name="network", service_contains=["Cloud CDN", "Traffic Director", "Cloud NAT"]),
    CategoryRule(name="network", sku_contains=["Egress", "Ingress", "Network Interconnect", "External IP"]),
    # Compute / Engine / GKE
    CategoryRule(name="compute", service_contains=["Compute Engine", "Kubernetes Engine"]),
    CategoryRule(name="compute", sku_contains=["vCPU", "RAM", "GPU", "TPU VM"]),
    # BigQuery（如果想把它单列）
    CategoryRule(name="bigquery", service_contains=["BigQuery"]),
    # VPC / Logging / Monitoring 可按需扩展
    CategoryRule(name="logging", service_contains=["Cloud Logging"]),
    CategoryRule(name="monitoring", service_contains=["Cloud Monitoring", "Operations Suite"]),
    # 兜底
    CategoryRule(name="other"),
]

def categorize(service: str, sku: str, rules: List[CategoryRule] = DEFAULT_CATEGORY_RULES) -> str:
    s = (service or "").lower()
    k = (sku or "").lower()
    for r in rules:
        hit_service = any(sub.lower() in s for sub in (r.service_contains or []))
        hit_sku     = any(sub.lower() in k for sub in (r.sku_contains or []))
        if hit_service or hit_sku or (not r.service_contains and not r.sku_contains and r.name == "other"):
            return r.name
    return "other"

# ---------------------------------------
# 2) 主函数：按天 × 类别统计净花费 (cost+credits)
# ---------------------------------------
def get_daily_billing_by_category(
    project_id: str,
    dataset_id: str,
    table_id: str,
    start_iso: str,    # 例如 "2025-08-01T00:00:00Z"
    end_iso: str,      # 例如 "2025-08-25T00:00:00Z"
    *,
    billing_project: Optional[str] = None,   # 运行查询所用的 GCP Project（通常与导出表所在项目一致）
    filter_gcp_project_id: Optional[str] = None,  # 如需仅看某个“消耗发生的 GCP 项目”，加这个过滤
    category_rules: List[CategoryRule] = DEFAULT_CATEGORY_RULES,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    返回 (pivot_df, df_raw)
      - pivot_df: 行=day, 列=category, 值=net_cost
      - df_raw:   每条记录包含 day/service/sku/net_cost/category 等，便于审计
    """
    from google.cloud import bigquery
    import pandas as pd

    bq_project = billing_project or project_id
    client = bigquery.Client(project=bq_project)

    table_ref = f"`{project_id}.{dataset_id}.{table_id}`"

    # SQL：取日粒度 + service + sku，并把 credits（负数）并入净花费
    sql = f"""
    WITH base AS (
      SELECT
        DATE(usage_start_time) as day,
        service.description    as service,
        sku.description        as sku,
        cost,
        IFNULL((SELECT SUM(c.amount) FROM UNNEST(credits) c), 0) AS credits
      FROM {table_ref}
      WHERE usage_start_time >= @start_date
        AND usage_start_time <  @end_date
        {"AND project.id = @gcp_project_id" if filter_gcp_project_id else ""}
    )
    SELECT
      day, service, sku,
      ROUND(SUM(cost + credits), 6) AS net_cost
    FROM base
    GROUP BY day, service, sku
    ORDER BY day, service, sku
    """

    params = [
        bigquery.ScalarQueryParameter("start_date", "TIMESTAMP", start_iso),
        bigquery.ScalarQueryParameter("end_date", "TIMESTAMP", end_iso),
    ]
    if filter_gcp_project_id:
        params.append(bigquery.ScalarQueryParameter("gcp_project_id", "STRING", filter_gcp_project_id))

    job = client.query(sql, job_config=bigquery.QueryJobConfig(query_parameters=params))
    df = job.result().to_dataframe(create_bqstorage_client=True)

    if df.empty:
        # 返回空透视表
        return pd.DataFrame(), df

    # 应用分类规则
    df["category"] = [categorize(s, k, category_rules) for s, k in zip(df["service"], df["sku"])]

    # 生成 pivot：day × category
    pivot = df.pivot_table(index="day", columns="category", values="net_cost", aggfunc="sum", fill_value=0)
    pivot = pivot.sort_index()

    return pivot, df

# -------------------------
# 3) 示例用法
# -------------------------
def main(
    project_id: str,
    dataset_id: str,
    table_id: str = None,
    billing_account_id: str = None,
    start_iso: str = None,
    end_iso: str = None,
    billing_project: str = None,
    filter_gcp_project_id: str = None,
    output_csv: str = None,
    raw_output_csv: str = None,
):
    if not project_id:
        raise ValueError("--project is required for billing")
    if not dataset_id:
        raise ValueError("--dataset is required for billing")
    if not table_id:
        if not billing_account_id:
            raise ValueError("Either --table or --billing-account is required for billing")
        table_id = f"gcp_billing_export_resource_v1_{billing_account_id.replace('-', '_')}"
    if not start_iso or not end_iso:
        raise ValueError("--start and --end are required, e.g. 2026-06-01T00:00:00Z")

    pivot_df, df_raw = get_daily_billing_by_category(
        project_id=project_id,
        dataset_id=dataset_id,
        table_id=table_id,
        start_iso=start_iso,
        end_iso=end_iso,
        billing_project=billing_project or project_id,
        filter_gcp_project_id=filter_gcp_project_id,
        category_rules=DEFAULT_CATEGORY_RULES,
    )

    print("=== Daily net cost by category ===")
    print(pivot_df.tail(10))

    if output_csv:
        pivot_df.to_csv(output_csv, index=True)
        print(f"\nWrote summary CSV: {output_csv}")
    if raw_output_csv:
        df_raw.to_csv(raw_output_csv, index=False)
        print(f"Wrote raw CSV: {raw_output_csv}")


if __name__ == '__main__':
    raise SystemExit("Use `jobman billing ...` so required options are explicit.")
