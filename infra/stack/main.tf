terraform {
  required_version = ">= 1.5"
  required_providers { aws = { source = "hashicorp/aws", version = "~> 5.0" } }
}
provider "aws" { region = var.region }

variable "region"        { default = "us-east-1" }
variable "bucket_name"   { type = string }
variable "run_label"     { type = string }
variable "instance_type" { default = "g4dn.xlarge" }
variable "ami_id"        { default = "ami-040726270aef8905a" }
variable "seeds"         { default = "0 1 2" }
variable "steps"         { default = 300 }
variable "job_script"    { default = "job_ladder.sh" }
variable "git_commit"    { type = string }
variable "corpora"       { default = "" }   # job_ladder.sh: space-separated corpus list; empty keeps its default   # the instance has no .git; the launcher passes it
variable "max_hours"     { default = 6 }
variable "kill_hours"    { default = 7 }   # hard wall-clock shutdown, regardless of upload state
variable "workers"       { default = 3 }

module "box" {
  source        = "../modules/scgpt_instance"
  name          = "lamprey-${var.run_label}"
  instance_type = var.instance_type
  ami_id        = var.ami_id
  bucket_name   = var.bucket_name
  root_volume_gb = 80
  user_data = templatefile("${path.module}/../boot.sh.tftpl", {
    bucket    = var.bucket_name
    run_id    = var.run_label
    seeds     = var.seeds
    steps      = var.steps
    job_script = var.job_script
    git_commit = var.git_commit
    corpora    = var.corpora
    max_hours  = var.max_hours
    kill_hours = var.kill_hours
    workers   = var.workers
  })
}
output "instance_id"     { value = module.box.instance_id }
output "resolved_ami_id" { value = module.box.resolved_ami_id }
