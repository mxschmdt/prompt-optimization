def get_demonstration_prompt_template(prompt_template: str, demonstration_data: dict):
    prompt_template_with_demo = prompt_template.format(**demonstration_data)
    prompt_template_with_demo += "\n\n" + demonstration_data["response"]
    prompt_template_with_demo += "\n\n" + prompt_template
    prompt_template_with_demo += "\n\n" + demonstration_data["generation_prefix"]
    return prompt_template_with_demo
