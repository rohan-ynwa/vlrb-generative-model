variable "name" {
  description = "Prefix for every resource the module creates."
  type        = string
  default     = "scgpt-finetune"
}

variable "instance_type" {
  description = "GPU instance type. g5.xlarge is one A10G with 24 GB."
  type        = string
  default     = "g5.xlarge"
}

variable "ami_id" {
  description = "Pinned AMI. Leave empty only for the first plan, then copy resolved_ami_id here so every seed boots the same image."
  type        = string
  default     = ""
}

variable "ami_name_pattern" {
  description = "Name filter used to find the Deep Learning AMI when ami_id is empty."
  type        = string
  default     = "Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04) *"
}

variable "root_volume_gb" {
  description = "Size of the gp3 root volume in GB."
  type        = number
  default     = 100
}

variable "bucket_name" {
  description = "S3 bucket the instance reads inputs from and writes results to. Created by the storage stack, not by this module."
  type        = string
}

variable "subnet_id" {
  description = "Subnet to launch in. Empty picks the default-VPC subnet in the first zone that offers instance_type."
  type        = string
  default     = ""
}

variable "ssh_cidr" {
  description = "CIDR allowed to reach port 22, for example \"203.0.113.7/32\". Empty means no inbound access; use SSM Session Manager instead."
  type        = string
  default     = ""
}

variable "key_name" {
  description = "EC2 key pair for SSH. Only needed when ssh_cidr is set."
  type        = string
  default     = null
}

variable "user_data" {
  description = "Boot script, for example the job runner. Empty boots an idle box."
  type        = string
  default     = ""
}

variable "shutdown_behavior" {
  description = "What happens when the job runs `shutdown -h now`. terminate also deletes the root volume, so nothing keeps billing."
  type        = string
  default     = "terminate"

  validation {
    condition     = contains(["stop", "terminate"], var.shutdown_behavior)
    error_message = "shutdown_behavior must be stop or terminate."
  }
}

variable "tags" {
  description = "Extra tags for every resource."
  type        = map(string)
  default     = {}
}
