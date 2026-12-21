#import "@preview/scholia:0.1.0": *
#import "macros.typ": *

#let frame-it-marker = "_THIS-IS-METADATA-USED-FOR-FRAME-IT-FRAMES"
#let is-frame-caption(body) = {
  if body == none or "children" not in body.fields() {
    false
  } else {
    let first = body.children.first()
    if first == none or "value" not in first.fields() {
      false
    } else {
      let value = first.value
      value != none and value.len() > 0 and value.at(0, default: none) == frame-it-marker
    }
  }
}
#show figure.caption: it => {
  if is-frame-caption(it.body) {
    it
  } else {
    text(
      font: ("KaiTi", "Kaiti SC", "STKaiti", "SimSun", "Songti SC", "STSong", "Times New Roman"),
      size: 9.5pt,
      fill: rgb("#6B7686"),
    )[ #it ]
  }
}

#show: scholia.with(
  prose: "book",
  fonts: (
    body: ("Times New Roman", "Libertinus Serif"),
    cjk: ("SimSun", "Songti SC", "STSong", "Times New Roman"),
    heading: ("Times New Roman", "SimHei", "Microsoft YaHei", "Heiti SC", "STHeiti"),
    sans: ("Microsoft YaHei", "Heiti SC", "STHeiti", "Arial", "Libertinus Serif"),
    mono: ("Consolas", "Menlo", "SimHei", "Heiti SC", "DejaVu Sans Mono"),
    math: ("Cambria Math", "STIX Two Math", "New Computer Modern Math"),
  ),
)

#set text(lang: "zh", size: 11.5pt)

// 版式：Typst 对段落与标题的统一接口（/writer skill scholia-typst 规范）。
#set par(
  leading: 1.35em,
  spacing: 1.15em,
  first-line-indent: (amount: 2em, all: true),
  justify: true,
)
#show outline: set par(leading: 0.72em, spacing: 0.6em, first-line-indent: 0em)
#show outline.entry: set text(size: 10.3pt)
#show outline.entry.where(level: 2): it => block(above: 0pt, below: 10.5pt, it)
#show outline.entry.where(level: 1): it => block(above: 16pt, below: 10.5pt, sticky: true, it)
#show bibliography: set par(first-line-indent: 0em)
#set list(indent: 2em)
#show list: set par(first-line-indent: 0em)
#show enum: set par(first-line-indent: 0em)
#show table: set par(first-line-indent: 0em)
#show table: set text(size: 8.8pt)
#set table(stroke: none, inset: (x: 5pt, y: 3.6pt), align: center + horizon)

#show figure.where(kind: "frame"): set block(above: 16pt, below: 16pt)
#show figure.where(kind: "frame"): set par(
  leading: 1.25em,
  spacing: 0.9em,
  first-line-indent: (amount: 2em, all: false),
)

#show heading.where(level: 1): it => {
  pagebreak(weak: true)
  counter(figure.where(kind: "frame")).update(0)
  block(breakable: false, above: 0.3em, below: 1.35em, width: 100%)[
    #if it.numbering != none {
      text(font: heading-font, weight: "bold", size: 11pt, fill: heading-muted)[#counter(heading).display()]
      h(0.7em)
    }
    #text(font: heading-font, weight: "bold", size: 16pt, fill: heading-blue)[#it.body]
    #v(0.45em)
    #line(length: 100%, stroke: 1.1pt + heading-blue)
  ]
}
#show heading.where(level: 2): it => block(
  breakable: false,
  sticky: true,
  above: 1.4em,
  below: 1.4em,
  width: 100%,
)[
  #set par(first-line-indent: 0em)
  #text(font: heading-font, weight: "bold", size: 13pt, fill: heading-teal)[
    #if it.numbering != none [#counter(heading).display() ]
    #it.body
  ]
]
#show heading.where(level: 3): it => block(
  breakable: false,
  sticky: true,
  above: 1.4em,
  below: 1.4em,
  width: 100%,
)[
  #set par(first-line-indent: 0em)
  #text(font: ("Microsoft YaHei", "Heiti SC", "STHeiti", "KaiTi", "Kaiti SC", "STKaiti"), weight: "semibold", size: 12pt, fill: heading-blue)[
    #if it.numbering != none [#counter(heading).display() ]
    #it.body
  ]
]
#show strong: it => {
  set text(font: ("Microsoft YaHei", "Heiti SC", "STHeiti", "SimHei", "SimSun", "Songti SC", "STSong"), weight: "semibold")
  it
}

// ===========================================================================
// 封面
// ===========================================================================
#page(footer: none)[
  #set par(first-line-indent: 0em)
  #v(1fr)
  #align(center)[
    #text(font: heading-font, weight: "bold", size: 27pt, fill: heading-blue)[旋律的扰动与重建]
    #v(0.5cm)
    #text(font: heading-font, size: 14.5pt, fill: heading-teal)[基于吸收态离散扩散模型的流行旋律生成与重建]
    #v(0.9cm)
    #line(length: 34%, stroke: 1pt + heading-blue)
    #v(1.1cm)
    #text(size: 11.5pt)[课程研究组]
    #v(0.35cm)
    #text(size: 10.5pt, fill: heading-muted)[2026 年 12 月 20 日]
  ]
  #v(1fr)
]

#outline(title: [目录], depth: 2, indent: 1.5em)

#include "sections/00_abstract.typ"
#include "sections/01_intro.typ"
#include "sections/02_data.typ"
#include "sections/03_model.typ"
#include "sections/04_reconstruction.typ"
#include "sections/05_generation.typ"
#include "sections/06_statistics.typ"
#include "sections/07_scaling.typ"
#include "sections/08_conclusion.typ"
#include "sections/09_references.typ"
#include "sections/10_appendix.typ"
