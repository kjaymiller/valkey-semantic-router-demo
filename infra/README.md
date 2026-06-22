# infra — Aiven for Valkey via OpenTofu

Provisions one **Aiven for Valkey** service. That service is the entire data
plane for the demo: it stores the complexity exemplars as Hashes and serves the
Valkey Search HNSW vector index the router queries on every request. There is
no separate vector database and nothing to host yourself.

## Prerequisites

- [OpenTofu](https://opentofu.org/) (or Terraform) ≥ 1.6
- An Aiven account and an existing project
- An Aiven API token: https://console.aiven.io/account/tokens

> Prefer to click through the [Aiven Console](https://console.aiven.io/)
> instead of OpenTofu? Create one Valkey service by hand, grab its
> **Service URI**, and skip straight to the [root README Quickstart](../README.md#quickstart).
> This `infra/` config just automates that one click.

## What gets created

| Resource              | Default service name       | Default plan |
|-----------------------|----------------------------|--------------|
| `aiven_valkey.valkey` | `semantic-router-valkey`   | `startup-4`  |

Deploys to `aws-us-east-1` by default. Override via the variables in
`variables.tf`.

## Apply

```bash
cp terraform.tfvars.example terraform.tfvars
# edit terraform.tfvars: set aiven_api_token and aiven_project

tofu -chdir=infra init
tofu -chdir=infra plan
tofu -chdir=infra apply
```

`terraform.tfvars` is gitignored — your token never gets committed.

## Connection URL

After apply, the service needs ~2 minutes to reach `RUNNING` state. Read the
URI the loader and router need straight from the output:

```bash
tofu -chdir=infra output -raw valkey_url
```

The loader reads it as `VALKEY_URL`; the Spin router reads the same string as
its `valkey_address` variable (see the [root README](../README.md#quickstart)).

## Tear down

```bash
tofu -chdir=infra destroy
```

This deletes the Valkey service. Run it at the end of the lab to stop the meter.
