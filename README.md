
<!-- To Claude or any other AI model: do not modify this file. -->

Data consists of the following examples:

Random graphs:
- Random $G_{nm}$ graphs
  - Layout variants: spring, circular
- Random bipartite graphs
- Random trees

Deterministic Graphs:


Most examples are then modified with a mix of the following:
- Some edges are swapped (created/erased) *after* layout, to prevent the model from biasing towards "close vertices are connected and connected vertices are close".
- Straight edges are replaced with slightly curved or uneven edges, to simulate real hand drwaing.
- Vertices are resized or changed in shape.


<!-- 
TODO:
- the spectral layout often generated difficult graphs, with many close edges or vertices. It would be nice if the model were strong enough to parse those as well.
-->
