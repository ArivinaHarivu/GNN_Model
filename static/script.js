const drop=document.getElementById('drop');

drop.addEventListener('dragover',e=>e.preventDefault());

drop.addEventListener('drop',async e=>{
e.preventDefault();

const file=e.dataTransfer.files[0];
const fd=new FormData();
fd.append('file',file);

const res=await fetch('/upload',{
method:'POST',
body:fd
});

const data=await res.json();

document.getElementById('viewer').src=data.viewer;
document.getElementById('info').innerHTML=`
<h3>Mesh Information</h3>
Points: ${data.points}<br>
Cells: ${data.cells}<br>
Bounds: ${data.bounds}
`;
});
