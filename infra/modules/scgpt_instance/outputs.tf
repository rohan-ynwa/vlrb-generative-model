output "instance_id" {
  value = aws_instance.this.id
}

output "resolved_ami_id" {
  description = "The AMI actually used. Pin it as ami_id after the first apply."
  value       = local.ami_id
}

output "availability_zone" {
  value = aws_instance.this.availability_zone
}

output "public_ip" {
  value = aws_instance.this.public_ip
}

output "role_name" {
  value = aws_iam_role.this.name
}

output "ssm_session_command" {
  description = "Open a shell on the box without SSH (needs the Session Manager plugin)."
  value       = "aws ssm start-session --target ${aws_instance.this.id}"
}
