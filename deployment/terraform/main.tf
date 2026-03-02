locals {
  base_tags = {
    DeploymentSource = "Terraform"
    Environment      = var.environment
    GitRepo          = var.git_repo
  }
}

module "naming" {
  source  = "registry.terraform.io/azure/naming/azurerm"
  version = "0.4.3"
  suffix = [
    "upso-flow-analyzer",
    var.environment,
    var.location_suffix,
  ]
}

removed {
  from = azurerm_resource_group.rg

  lifecycle {
    destroy = false
  }
}

data "azurerm_resource_group" "rg" {
  name = module.naming.resource_group.name
}

module "aks_workload_identity" {
  source = "git::ssh://git@github.com/flowmeter-nxt/gaia-terraform-modules.git?ref=aks/workload-identity/v1.0.2"

  location               = var.resource_group_location
  resource_group_name    = data.azurerm_resource_group.rg.name
  cluster_resource_group = data.terraform_remote_state.base_infra.outputs.base_infra.aks_cluster_rg
  cluster_name           = data.terraform_remote_state.base_infra.outputs.base_infra.aks_cluster_name
  cluster_namespace      = "dagster-${var.environment}"
  service_name           = "upso-flow-analyzer"
  managed_identity_name  = "upso-flow-analyzer-sa"
  tags                   = local.base_tags
}

module "aks_workload_identity_external_secrets" {
  source = "git::ssh://git@github.com/flowmeter-nxt/gaia-terraform-modules.git?ref=aks/workload-identity/v1.0.2"

  location               = var.resource_group_location
  resource_group_name    = data.azurerm_resource_group.rg.name
  cluster_resource_group = data.terraform_remote_state.base_infra.outputs.base_infra.aks_cluster_rg
  cluster_name           = data.terraform_remote_state.base_infra.outputs.base_infra.aks_cluster_name
  cluster_namespace      = "dagster-${var.environment}"
  service_name           = "upso-flow-analyzer-external-secrets"
  managed_identity_name  = "upso-flow-analyzer-external-secrets-sa"
  tags                   = local.base_tags
}

module "keyvault" {
  source  = "Azure/avm-res-keyvault-vault/azurerm"
  version = "0.10.2"

  location            = data.azurerm_resource_group.rg.location
  name                = module.naming.key_vault.name_unique
  resource_group_name = data.azurerm_resource_group.rg.name
  tenant_id           = data.azurerm_client_config.current.tenant_id
  private_endpoints = {
    primary = {
      subnet_resource_id = data.azurerm_subnet.private_endpoints.id
      private_dns_zone_resource_ids = [
        data.terraform_remote_state.base_infra.outputs.base_infra.private_dns_zone_resource_ids.azure_key_vault
      ]
    }
  }

  role_assignments = {
    deployment_user_kv_admin = {
      role_definition_id_or_name = "Key Vault Administrator"
      principal_id               = module.aks_workload_identity_external_secrets.managed_identity_principal_id
    }
  }

  public_network_access_enabled = true
  tags                          = local.base_tags
}
