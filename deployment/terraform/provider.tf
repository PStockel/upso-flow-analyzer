terraform {
  required_providers {
    azurerm = {
      source  = "hashicorp/azurerm"
      version = ">= 4.0.0"
    }
    kubernetes = {
      source  = "hashicorp/kubernetes"
      version = ">= 2.0.0, < 3.0.0"
    }
  }

  backend "azurerm" {}

  required_version = ">= 1.1.0"
}

provider "azurerm" {
  features {}
  subscription_id = "4ae604b3-68cf-428f-80f2-be21d3e395b5"
}

data "terraform_remote_state" "base_infra" {
  backend = "azurerm"
  config = {
    resource_group_name  = "rg-terraform-northeu-dev"
    storage_account_name = "strnxtflowtfnortheudev"
    key                  = "terraform.tfstate"
    subscription_id      = "4ae604b3-68cf-428f-80f2-be21d3e395b5"
    container_name       = "nxt"
    use_azuread_auth     = true
  }
}

locals {
  # kube_config = data.terraform_remote_state.base_infra.outputs.base_infra.kube_config
  kube_config = data.azurerm_kubernetes_cluster.data.kube_admin_config
}

data "azurerm_kubernetes_cluster" "data" {
  resource_group_name = "rg-base-dev-northeu"
  name                = "aks-base-dev-northeu"
}

data "azurerm_client_config" "current" {}

provider "kubernetes" {
  host = local.kube_config[0].host
  cluster_ca_certificate = base64decode(local.kube_config[0].cluster_ca_certificate)
  exec {
    api_version = "client.authentication.k8s.io/v1beta1"
    command     = "kubelogin"
    args = [
      "get-token",
      "--login",
      "azurecli",
      "--environment",
      "AzurePublicCloud",
      "--tenant-id",
      data.azurerm_client_config.current.tenant_id,
      "--server-id",
      # https://azure.github.io/kubelogin/concepts/aks.html#azure-kubernetes-service-aad-server
      "6dae42f8-4368-4678-94ff-3960e28e3630",
    ]
  }
}
