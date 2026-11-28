---
title: ''
summary: ''
date: 2026-11-28
type: landing

sections:
  - block: resume-biography-3
    content:
      username: me
      text: ''
      headings:
        about: 'About Me'
        education: 'Education'
        interests: 'Research Interests'
    design:
      background:
        gradient_mesh:
          enable: true
      name:
        size: md
      avatar:
        size: medium
        shape: circle

  - block: markdown
    content:
      title: 'Research Focus'
      subtitle: ''
      text: |-
        I am currently an M.S. student at the **School of Computer Science and Technology, University of Chinese Academy of Sciences (UCAS)**.

        My research aims to build **efficient, principled, and scalable post-training algorithms** for Large Language Models, with a particular focus on **Knowledge Distillation (divergence geometry, hybrid supervision)**, **On-Policy / Multi-Teacher Distillation (OPD / MOPD)**, and **Reinforcement Learning**.

        Feel free to reach out via [email](mailto:guanghui6691@gmail.com) for research discussions or collaborations.
    design:
      columns: '1'

  - block: collection
    id: papers
    content:
      title: Featured Publications
      filters:
        folders:
          - publications
        featured_only: true
    design:
      view: article-grid
      columns: 2

  - block: collection
    content:
      title: All Publications & Technical Reports
      text: ''
      filters:
        folders:
          - publications
        exclude_featured: false
    design:
      view: citation

  - block: collection
    id: blog
    content:
      title: Latest Technical Blog
      subtitle: 'Notes on LLM Post-Training, OPD/MOPD, RL, and Research Papers'
      text: ''
      page_type: blog
      count: 6
      order: desc
    design:
      view: card
      spacing:
        padding: [0, 0, 0, 0]
---
