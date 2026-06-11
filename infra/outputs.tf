output "valkey_url" {
  value       = aiven_valkey.valkey.service_uri
  sensitive   = true
  description = "Connection URI for the Valkey service. Set as VALKEY_URL for the loader and as the router's valkey_address variable."
}

output "valkey_service_name" {
  value       = aiven_valkey.valkey.service_name
  description = "Aiven service name for the Valkey instance."
}
