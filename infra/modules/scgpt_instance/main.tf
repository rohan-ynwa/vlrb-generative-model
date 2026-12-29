data "aws_partition" "current" {}

data "aws_ec2_instance_type_offerings" "gpu" {
  location_type = "availability-zone"

  filter {
    name   = "instance-type"
    values = [var.instance_type]
  }
}

data "aws_vpc" "default" {
  count   = var.subnet_id == "" ? 1 : 0
  default = true
}

data "aws_subnets" "eligible" {
  count = var.subnet_id == "" ? 1 : 0

  filter {
    name   = "vpc-id"
    values = [data.aws_vpc.default[0].id]
  }
  filter {
    name   = "availability-zone"
    values = data.aws_ec2_instance_type_offerings.gpu.locations
  }
  filter {
    name   = "default-for-az"
    values = ["true"]
  }
}

data "aws_ami" "dlami" {
  count       = var.ami_id == "" ? 1 : 0
  most_recent = true
  owners      = ["amazon"]

  filter {
    name   = "name"
    values = [var.ami_name_pattern]
  }
  filter {
    name   = "architecture"
    values = ["x86_64"]
  }
  filter {
    name   = "state"
    values = ["available"]
  }
}

locals {
  ami_id = var.ami_id != "" ? var.ami_id : data.aws_ami.dlami[0].id
  # Sorted so the same subnet is chosen on every apply.
  subnet_id = var.subnet_id != "" ? var.subnet_id : try(sort(data.aws_subnets.eligible[0].ids)[0], "")
  tags      = merge({ Project = "receiver-cell-generation", Component = var.name }, var.tags)
  bucket    = "arn:${data.aws_partition.current.partition}:s3:::${var.bucket_name}"
}

# ---------------- network ----------------

resource "aws_security_group" "this" {
  name_prefix = "${var.name}-"
  description = "scGPT fine-tune instance: outbound only unless ssh_cidr is set"
  vpc_id      = var.subnet_id == "" ? data.aws_vpc.default[0].id : null
  tags        = local.tags

  lifecycle {
    create_before_destroy = true
  }
}

resource "aws_vpc_security_group_egress_rule" "all" {
  security_group_id = aws_security_group.this.id
  description       = "Package installs, Hugging Face, S3"
  ip_protocol       = "-1"
  cidr_ipv4         = "0.0.0.0/0"
}

resource "aws_vpc_security_group_ingress_rule" "ssh" {
  count             = var.ssh_cidr == "" ? 0 : 1
  security_group_id = aws_security_group.this.id
  description       = "SSH from one address"
  ip_protocol       = "tcp"
  from_port         = 22
  to_port           = 22
  cidr_ipv4         = var.ssh_cidr
}

# ---------------- identity ----------------

data "aws_iam_policy_document" "assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["ec2.amazonaws.com"]
    }
  }
}

data "aws_iam_policy_document" "bucket" {
  statement {
    sid       = "ListRunBucket"
    actions   = ["s3:ListBucket"]
    resources = [local.bucket]
  }
  statement {
    sid       = "ReadWriteRunObjects"
    actions   = ["s3:GetObject", "s3:PutObject", "s3:DeleteObject"]
    resources = ["${local.bucket}/*"]
  }
}

resource "aws_iam_role" "this" {
  name_prefix        = "${var.name}-"
  assume_role_policy = data.aws_iam_policy_document.assume.json
  tags               = local.tags
}

resource "aws_iam_role_policy" "bucket" {
  name   = "run-bucket"
  role   = aws_iam_role.this.id
  policy = data.aws_iam_policy_document.bucket.json
}

resource "aws_iam_role_policy_attachment" "ssm" {
  role       = aws_iam_role.this.name
  policy_arn = "arn:${data.aws_partition.current.partition}:iam::aws:policy/AmazonSSMManagedInstanceCore"
}

resource "aws_iam_instance_profile" "this" {
  name_prefix = "${var.name}-"
  role        = aws_iam_role.this.name
  tags        = local.tags
}

# ---------------- instance ----------------

resource "aws_instance" "this" {
  ami                                  = local.ami_id
  instance_type                        = var.instance_type
  subnet_id                            = local.subnet_id
  vpc_security_group_ids               = [aws_security_group.this.id]
  iam_instance_profile                 = aws_iam_instance_profile.this.name
  associate_public_ip_address          = true
  key_name                             = var.key_name
  instance_initiated_shutdown_behavior = var.shutdown_behavior
  user_data                            = var.user_data == "" ? null : var.user_data
  user_data_replace_on_change          = true

  metadata_options {
    http_endpoint = "enabled"
    http_tokens   = "required"
  }

  root_block_device {
    volume_size           = var.root_volume_gb
    volume_type           = "gp3"
    encrypted             = true
    delete_on_termination = true
    tags                  = local.tags
  }

  tags = merge(local.tags, { Name = var.name })

  lifecycle {
    precondition {
      condition     = local.subnet_id != ""
      error_message = "No default-VPC subnet in a zone that offers ${var.instance_type}. Set subnet_id."
    }
  }

  # The instance profile can take a few seconds to become usable after creation.
  depends_on = [aws_iam_role_policy.bucket, aws_iam_role_policy_attachment.ssm]
}
