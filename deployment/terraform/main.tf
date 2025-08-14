module "naming" {
  source  = "registry.terraform.io/azure/naming/azurerm"
  version = "v0.4.2"
  suffix = [
    "upso-flow-analyzer",
    var.environment,
    var.location_suffix,
  ]
}

resource "azurerm_resource_group" "rg" {
  location = var.resource_group_location
  name     = module.naming.resource_group.name
}

module "aks_workload_identity" {
  source = "git::ssh://git@github.com/gaia-nxt/terraform-modules.git?ref=aks/workload-identity/v1.0.2"

  location               = var.resource_group_location
  resource_group_name    = azurerm_resource_group.rg.name
  cluster_resource_group = data.terraform_remote_state.base_infra.outputs.base_infra.aks_cluster_rg
  cluster_name           = data.terraform_remote_state.base_infra.outputs.base_infra.aks_cluster_name
  cluster_namespace      = "dagster"
  service_name           = "upso-flow-analyzer"
  managed_identity_name  = "upso-flow-analyzer-sa"
}
