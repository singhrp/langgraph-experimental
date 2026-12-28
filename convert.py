{
  "metadata": {
    "adr_id": "ADR-2024-017",
    "title": "Multi-Tenant Real-Time Fraud Detection Pipeline - Event-Driven Streaming with Dedicated Tenant Shards",
    "status": "Accepted",
    "deciders": [
      "Principal Architect",
      "Platform Eng Lead",
      "Security Eng Lead",
      "FinOps Lead"
    ],
    "related_docs": [
      "RFC-Fraud-Pipeline-v2",
      "Security Review SR-114",
      "Cost Governance Policy FP-09"
    ]
  },
  "metrics": {
    "steady_state_events_per_sec": "5,000",
    "burst_events_per_sec": "25,000",
    "burst_multiplier": "5x",
    "p99_latency_target": "40ms",
    "max_standard_tenants_per_partition": 50,
    "broker_headroom": "30-40%",
    "flink_checkpoint_interval": "10-15s",
    "mme_scale_out_target": null
  },
  "components": [
    {
      "component": "Component",
      "role": "Role",
      "key_design_choices": "Key Design Choices"
    },
    {
      "component": "Amazon MSK",
      "role": "Durable, ordered event ingestion",
      "key_design_choices": "Partitioned by tenant_id hash mod N; premium = 1-3 dedicated partitions sized to peak TPS; standard = consistent-hash pool (\u226450 tenants/partition); 3-AZ spread, RF=3, min.insync.replicas=2"
    },
    {
      "component": "Cruise Control",
      "role": "Automated partition/broker rebalancing",
      "key_design_choices": "Triggered on CloudWatch alarms (BytesInPerSec/partition lag skew); mitigated by 30-40% pre-provisioned broker headroom to cover the minutes-scale rebalance latency"
    },
    {
      "component": "Flink on Kinesis Data Analytics (KDA)",
      "role": "Stateful feature enrichment, windowed aggregation",
      "key_design_choices": "Exactly-once via Kafka transactional producer; checkpoints to S3 every 10-15s; cooperative-sticky consumer group assignor minimizes rebalance pause; auto-scales parallelism on millisBehindLatest"
    },
    {
      "component": "ElastiCache (Redis)",
      "role": "Low-latency feature store (velocity counters, device/IP reputation, rolling aggregates)",
      "key_design_choices": "Dedicated cluster per premium tenant; shared cluster with tenant-prefixed keys + hash-tags for standard tenants to co-locate related keys and bound cross-tenant lock contention"
    },
    {
      "component": "SageMaker Multi-Model Endpoint (MME)",
      "role": "Real-time fraud inference",
      "key_design_choices": "Multi-AZ, provisioned-concurrency floor per AZ (sized to p99 baseline), auto-scaling policy on InvocationsPerInstance; sub-10s scale-out chosen specifically to meet 5x burst within latency budget"
    },
    {
      "component": "DynamoDB (on-demand + Global Tables)",
      "role": "Immutable audit/decision log for compliance",
      "key_design_choices": "Per-tenant CMK via encryption context; on-demand capacity avoids provisioning for burst; global tables for DR"
    },
    {
      "component": "Delayed-Processing DLQ",
      "role": "Back-pressure valve",
      "key_design_choices": "Only standard-tier traffic is shed when consumer lag crosses threshold; premium-tier SLA is structurally protected"
    },
    {
      "component": "IAM / Kafka ACLs / KMS",
      "role": "Tenant isolation enforcement",
      "key_design_choices": "Per-tenant consumer-group principals scoped to"
    }
  ]
}